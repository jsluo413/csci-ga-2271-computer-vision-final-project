"""Fit a scorer on packed events and average logits and offsets across draws."""

from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .reconnect_data import rotations
from .reconnect_net import Reconnector, objective
from . import reconnect_hard as hard
from .reconnect_sources import inventory
import hashlib
import json


def forward(model, batch, mask=False):
    return model(batch["xyz"], batch["centers"], batch["pieces"], batch["nb"], mask_shape=mask)


def step(model, batch, opt, cfg, auxiliary=None, share=0.0):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch["xyz"].is_cuda):
        score, delta = forward(model, batch)
    loss, terms = objective(score, delta, batch, cfg)
    extra = []
    if auxiliary is not None:
        args, target, weights = auxiliary
        query, _ = model(*args)
        hard_loss = hard.query_bce(query, target, weights)
        extra = [loss.detach()[None], hard_loss.detach()[None]]
        loss = (1 - share) * loss + share * hard_loss
    elif share:
        raise ValueError("A positive auxiliary loss share requires crossed queries")
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
    opt.step()
    return torch.cat([loss.detach()[None], terms, grad[None], *extra])


@torch.no_grad()
def predict(model, dataset, cfg, mask=False):
    model.eval()
    rows = []
    for ids in dataset.groups(cfg):
        draws = []
        for rep in range(dataset.xyz.shape[1]):
            score, delta = forward(model, dataset.batch(ids, rep), mask)
            draws.append(torch.cat((score[:, None], delta.flatten(1)), 1))
        rows.append(torch.stack(draws).mean(0))
    pred = torch.cat(rows).cpu().numpy()
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite predictions")
    return pred


def fit_model(mode, seed, cfg, train, path, pilot, blocks=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tc = cfg["train"]
    share = cfg.get("hard", {}).get("loss_share", 0.0)
    columns = ["total", "link", "site", "rank", "grad"]
    if blocks is not None:
        columns += ["regular_total", "hard_bce"]
        # The auxiliary stream must not change the order or rotations of regular events.
        hard_rng = np.random.default_rng([cfg["hard"]["stream_seed"], seed])
    model = Reconnector(mode, cfg["model"]).to(train.device)
    if tc.get("initialize_from"):
        initialize(model, mode, seed, cfg, path)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    print(mode, seed, "parameters", sum(p.numel() for p in model.parameters()), flush=True)
    if pilot:
        b = train.batch(list(range(len(train.items))), 0)
        assert (b["xyz"].norm(dim=-1).max() <= 0.72001) and (
            b["labels"][b["rank"]] == torch.tensor([1, 0], device=train.device)
        ).all()
        steps = []
        aux = (
            hard.block_inputs(blocks, np.arange(len(blocks.table)), hard_rng, False)
            if blocks is not None
            else None
        )
        for _ in range(tc["overfit_steps"]):
            steps.append(step(model, b, opt, tc, aux, share))
        values = torch.stack(steps).cpu().numpy()
        with torch.no_grad():
            score, delta = forward(model, b)
            rank = b["rank"]
            good = (score[rank[:, 0]] > score[rank[:, 1]]).float().mean().item()
            site = (delta - b["delta"]).norm(dim=-1)[b["w_site"] > 0].mean().item()
        print(
            "overfit",
            mode,
            tuple(b["xyz"].shape),
            "initial/final",
            values[[0, -1]],
            "rank",
            good,
            "site_um",
            site,
            flush=True,
        )
        assert np.isfinite(values).all() and values[-1, 0] < values[0, 0] and values[0, 4] > 0
        pd.DataFrame(values, columns=columns).to_csv(path / "steps.csv", index=False)
        return model
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    history = []
    for epoch in range(tc["epochs"]):
        start = perf_counter()
        stats = []
        batches = list(train.groups(tc, rng))
        if blocks is not None:
            hard_ids = hard.epoch_blocks(len(blocks.table), len(batches), hard_rng)
        for i, ids in enumerate(batches):
            repeat = rng.integers(train.xyz.shape[1], size=len(ids))
            rot = rotations(len(ids), rng) if tc["rotate"] else None
            b = train.batch(ids, repeat, rot)
            aux = (
                hard.block_inputs(blocks, hard_ids[i], hard_rng, tc["rotate"])
                if blocks is not None
                else None
            )
            stats.append(step(model, b, opt, tc, aux, share) * len(ids))
        avg = torch.stack(stats).sum(0).cpu().numpy() / len(train.items)
        if not np.isfinite(avg).all():
            raise ValueError("Nonfinite training step")
        history.append(
            dict(
                epoch=epoch + 1,
                lr=opt.param_groups[0]["lr"],
                seconds=perf_counter() - start,
                steps=len(batches),
                hard_blocks=len(blocks.table) if blocks is not None else 0,
                **dict(zip(columns, avg.tolist(), strict=True)),
            )
        )
        scheduler.step()
        pd.DataFrame(history).to_csv(path / "history.csv", index=False)
        print(mode, seed, epoch + 1, np.round(avg, 5), round(history[-1]["seconds"], 2), flush=True)
    torch.save(
        dict(mode=mode, seed=seed, config=cfg, state_dict=model.state_dict()), path / "model.pt"
    )
    return model


def validate_checkpoint(ck, mode, seed, cfg):
    """Require the same model and graph and retain every source used by the checkpoint."""
    saved = ck["config"]
    if ck["mode"] != mode or ck["seed"] != seed:
        raise ValueError("Checkpoint mode or seed mismatch")
    if saved == cfg:
        return
    if (
        ("expansion" not in cfg and not cfg.get("train", {}).get("initialize_from"))
        or ("expansion" in saved and saved["expansion"] != cfg.get("expansion"))
        or any(saved[k] != cfg[k] for k in ("main", "extra", "fixed", "graph", "model"))
        or saved.get("hard", {}).get("root") != cfg.get("hard", {}).get("root")
    ):
        raise ValueError("Incompatible checkpoint, graph or review data")


def initialize(model, mode, seed, cfg, path):
    """Load only model weights. Audit the source fit manifests before a fresh AdamW run."""
    run = Path(cfg["train"]["initialize_from"])
    weights = run / f"{mode}_{seed}" / "model.pt"
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    validate_checkpoint(ck, mode, seed, cfg)
    if ck["config"] != json.loads((run / "config.json").read_text()):
        raise ValueError("Checkpoint does not belong to its source run")
    allowed = inventory(cfg)
    files = [weights, run / "config.json", run / "fit.csv"]

    def check_fit(name, table, columns):
        seen = pd.read_csv(run / name, dtype=str)
        fit = table[table.part.eq("fit")]
        if (
            seen.empty
            or ("part" in seen and not seen.part.eq("fit").all())
            or not pd.MultiIndex.from_frame(seen[columns])
            .isin(pd.MultiIndex.from_frame(fit[columns]))
            .all()
        ):
            raise ValueError(f"Initialization source {name} includes unknown or held-out data")

    check_fit("fit.csv", allowed, ["key", "body", "group"])
    if ck["config"].get("hard", {}).get("loss_share", 0):
        blocks = pd.read_csv(Path(cfg["hard"]["root"]) / "blocks.csv", dtype=str)
        check_fit("hard_fit.csv", blocks, ["body", "group", "first", "second"])
        files.append(run / "hard_fit.csv")
    model.load_state_dict(ck["state_dict"])
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (path / "initialization.json").write_text(
        json.dumps(dict(weights=str(weights), sha256=hashes, mode=mode, seed=seed), indent=2)
    )
    print("Initialized from", weights, hashes[str(weights)], flush=True)
