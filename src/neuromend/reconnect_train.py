"""Fit a scorer on packed events and average logits and offsets across draws."""

from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .reconnect_data import rotations
from .reconnect_net import Reconnector, objective
from . import reconnect_hard as hard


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
