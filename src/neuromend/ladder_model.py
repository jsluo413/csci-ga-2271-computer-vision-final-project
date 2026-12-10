"""Score candidate links with local skeleton crops, with radius (S1r) or without it (S1)."""

from __future__ import annotations

import csv
import itertools
import math

import numpy as np
import torch
from torch import nn

from .model_training import optimizer, parse_run, save_run, split_bodies


def load_bodies(root, bodies, device):
    """Index candidates across bodies. Each supervised example is one unordered fragment pair."""
    arrays = {k: [] for k in ("ep_xyz", "ep_skel", "ep_skel_n", "c_a", "c_b", "c_d")}
    groups, slices = [], {}
    endpoints = candidates = 0
    for body in sorted(bodies):
        with np.load(root / "bodies" / f"{body}.npz", allow_pickle=False) as data:
            frag, gt, labels = data["ep_frag"], data["gt"], data["c_label"]
            a, b, distances = data["c_a"], data["c_b"], data["c_d"]
            arrays["c_a"].append(a + endpoints)
            arrays["c_b"].append(b + endpoints)
            arrays["c_d"].append(distances)
            for key in ("ep_xyz", "ep_skel", "ep_skel_n"):
                arrays[key].append(data[key])
        fa, fb = frag[a], frag[b]
        left, right = np.minimum(fa, fb), np.maximum(fa, fb)
        for i, j in sorted({tuple(sorted((row[0], row[2]))) for row in gt}):
            same = (left == i) & (right == j)
            positive = np.flatnonzero(same & (labels == 1))
            if not positive.size:
                continue
            site = np.flatnonzero(same & (labels == 0))
            touches = np.isin(fa, [i, j]) | np.isin(fb, [i, j])
            pair = np.flatnonzero(touches & (labels == 2))
            groups.append(
                (
                    positive + candidates,
                    site[np.argsort(distances[site], kind="stable")] + candidates,
                    pair[np.argsort(distances[pair], kind="stable")] + candidates,
                )
            )
        slices[str(body)] = slice(candidates, candidates + len(labels))
        endpoints += len(frag)
        candidates += len(labels)
    tensors = {}
    for key, parts in arrays.items():
        dtype = torch.long if key in ("c_a", "c_b", "ep_skel_n") else torch.float32
        tensors[key] = torch.as_tensor(np.concatenate(parts), dtype=dtype, device=device)
    return tensors, groups, slices


def frames(xa, xb, gen):
    """Build an axis along a to b, then sample a roll and a handedness for each pair."""
    delta = xb - xa
    length = delta.norm(dim=1, keepdim=True)
    random = torch.randn(len(delta), 3, device=delta.device, generator=gen)
    axis = torch.where(
        length > 1e-6, delta / length.clamp_min(1e-6), nn.functional.normalize(random, dim=1)
    )
    v = torch.randn(len(delta), 3, device=delta.device, generator=gen)
    second = nn.functional.normalize(v - (v * axis).sum(1, keepdim=True) * axis, dim=1)
    sign = torch.randint(0, 2, (len(delta), 1), device=delta.device, generator=gen) * 2.0 - 1.0
    return torch.stack([axis, second, torch.cross(axis, second, dim=1) * sign], dim=1)


def side_tokens(t, ep, rot, side, scale, radius):
    """Build 15-channel endpoint crop features (geometry, side indicator, and skeleton flag)."""
    sk = t["ep_skel"][ep]
    count = t["ep_skel_n"][ep]
    mask = torch.arange(sk.shape[1], device=ep.device)[None] < count[:, None]
    features = sk.new_zeros((*sk.shape[:2], 15))
    features[..., :3] = torch.einsum("mtc,mkc->mtk", sk[..., :3], rot) / scale
    features[..., 3:6] = torch.einsum("mtc,mkc->mtk", sk[..., 3:6], rot)
    features[..., 6] = sk[..., 6] / scale
    if radius:
        features[..., 7] = sk[..., 7]
    features[..., 8] = side
    features[..., 10] = 1.0
    return features, mask


def mlp(widths):
    layers = []
    for a, b in itertools.pairwise(widths):
        layers.extend([nn.Linear(a, b), nn.ReLU()])
    return nn.Sequential(*layers)


class Scorer(nn.Module):
    """A zero output layer makes the initial candidate cost equal its Euclidean length."""

    def __init__(self, hidden, head):
        super().__init__()
        self.token = mlp([15, *hidden])
        self.head = mlp([hidden[-1], *head])
        self.out = nn.Linear(head[-1], 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feats, mask):
        h = self.token(feats).masked_fill(~mask[..., None], -torch.inf).amax(1)
        h = torch.where(mask.any(1, keepdim=True), h, torch.zeros_like(h))
        return self.out(self.head(h)).squeeze(-1)


def score_g(net, t, idx, scale, radius, gen):
    a, b = t["c_a"][idx], t["c_b"][idx]
    g = 0.0
    for p, q in ((a, b), (b, a)):
        rot = frames(t["ep_xyz"][p], t["ep_xyz"][q], gen)
        left, ml = side_tokens(t, p, rot, 1.0, scale, radius)
        right, mr = side_tokens(t, q, rot, -1.0, scale, radius)
        g = g + net(torch.cat([left, right], 1), torch.cat([ml, mr], 1))
    return g / 2


def soft_min(cost, mask, tau):
    """Return infinity for absent classes without differentiating logsumexp of all -inf."""
    masked = cost.masked_fill(~mask, torch.inf)
    if tau == 0:
        return masked.amin(1)
    empty = ~mask.any(1)
    logits = (-masked / tau).masked_fill(empty[:, None], 0)
    return (-tau * torch.logsumexp(logits, 1)).masked_fill(empty, torch.inf)


def edge_loss(cost, kind, margin, tau):
    """Rows contain positives (0), site negatives (1), pair negatives (2) and padding (-1)."""
    best = soft_min(cost, kind == 0, tau)
    site = torch.relu(margin + best - soft_min(cost, kind == 1, tau))
    pair = torch.relu(margin + best - soft_min(cost, kind == 2, tau))
    return site, pair


def sample_candidates(groups, tr, rng):
    hard = tr["hard_neg"]

    def sample(neg):
        return np.r_[neg[:hard], rng.permutation(neg[hard:])[: tr["rand_neg"]]]

    return [
        (rng.permutation(pos)[: tr["max_pos"]], sample(site), sample(pair))
        for pos, site, pair in groups
    ]


def batch_loss(net, tensors, groups, cfg, radius, gen):
    lengths = np.array([[len(x) for x in group] for group in groups], dtype=np.int64)
    width = lengths.sum(1).max()
    valid = torch.arange(width, device=gen.device) < torch.as_tensor(
        lengths.sum(1)[:, None], device=gen.device
    )
    flat = np.concatenate([x for group in groups for x in group])
    idx = torch.as_tensor(flat, device=gen.device)
    kinds = np.repeat(np.tile(np.arange(3), len(groups)), lengths.ravel())
    kind = torch.full(valid.shape, -1, device=gen.device)
    kind[valid] = torch.as_tensor(kinds, device=gen.device)
    correction = (
        cfg["bound_um"] * score_g(net, tensors, idx, cfg["local_radius_um"], radius, gen).tanh()
    )
    cost = torch.zeros(valid.shape, device=gen.device)
    cost[valid] = tensors["c_d"][idx] + correction
    model = cfg["model"]
    site, pair = edge_loss(cost, kind, model["margin_um"], model["softmin_um"])
    return (site + model["pair_weight"] * pair).mean()


@torch.no_grad()
def held_loss(net, tensors, groups, cfg, radius, gen):
    net.eval()
    start, total = 0, 0.0
    sizes = [sum(map(len, g)) for g in groups]
    while start < len(groups):
        end, width = start + 1, sizes[start]
        while (
            end < len(groups)
            and max(width, sizes[end]) * (end - start + 1) <= cfg["train"]["eval_candidates"]
        ):
            width = max(width, sizes[end])
            end += 1
        loss = batch_loss(net, tensors, groups[start:end], cfg, radius, gen)
        total += loss.item() * (end - start)
        start = end
    return total / len(groups)


@torch.no_grad()
def score_all(net, tensors, cfg, radius, gen):
    net.eval()
    scores = torch.empty_like(tensors["c_d"])
    for ids in torch.arange(len(scores), device=gen.device).split(4096):
        repeats = [
            score_g(net, tensors, ids, cfg["local_radius_um"], radius, gen)
            for _ in range(cfg["train"]["eval_rolls"])
        ]
        scores[ids] = torch.stack(repeats).mean(0)
    return scores.cpu().numpy()


def train(args, cfg):
    fit, held = split_bodies(args.split, cfg["kfold"], args.fold)
    with (args.data / "bodies.csv").open(newline="") as stream:
        counts = {int(r["body"]): int(r["gt_with_pos"]) for r in csv.DictReader(stream)}
    supervised = {body for body, n in counts.items() if n > 0}
    fit &= supervised
    held &= counts.keys()
    if not fit or not held & supervised:
        raise ValueError("Each split needs a body with positive candidates")
    model, tr = cfg["model"], cfg["train"]
    radius = cfg["rungs"][args.rung].get("radius", False)
    seed = cfg["kfold"]["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=args.device).manual_seed(seed)
    data, groups, _ = load_bodies(args.data, fit, args.device)
    val, val_groups, _ = load_bodies(args.data, held & supervised, args.device)
    if not groups or not val_groups:
        raise ValueError("Missing positive fragment pairs")
    net = Scorer(model["hidden"], model["head"]).to(args.device)
    steps = math.ceil(len(groups) / tr["batch_edges"])
    epochs = max(1, round(tr["steps"] / steps))
    opt, sched = optimizer(net, tr, epochs * steps)
    baseline = held_loss(net, val, val_groups, cfg, radius, gen)
    log = []
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(len(groups))
        total = 0.0
        for i in range(0, len(groups), tr["batch_edges"]):
            batch = [groups[k] for k in order[i : i + tr["batch_edges"]]]
            sample = sample_candidates(batch, tr, rng)
            loss = batch_loss(net, data, sample, cfg, radius, gen)
            ridx = torch.randint(
                len(data["c_d"]), (tr["reg_candidates"],), device=args.device, generator=gen
            )
            corr = cfg["bound_um"] * torch.tanh(
                score_g(net, data, ridx, cfg["local_radius_um"], radius, gen)
            )
            regularizer = corr.abs().pow(model["reg_power"]).mean()
            opt.zero_grad(set_to_none=True)
            (loss + model["reg_weight"] * regularizer).backward()
            opt.step()
            sched.step()
            total += loss.item() * len(batch)
        val_loss = None
        if (epoch + 1) % max(1, epochs // 20) == 0 or epoch + 1 == epochs:
            val_loss = held_loss(net, val, val_groups, cfg, radius, gen)
        log.append({"epoch": epoch, "train_loss": total / len(groups), "val_loss": val_loss})
    del data, val
    held_data, _, slices = load_bodies(args.data, held, args.device)
    scores = score_all(net, held_data, cfg, radius, gen)
    save_run(
        args.output,
        net,
        cfg,
        args.fold,
        seed,
        fit,
        held,
        log,
        rung=args.rung,
        initial_val_loss=baseline,
        steps=steps * epochs,
    )
    np.savez(args.output / "scores.npz", **{key: scores[sl] for key, sl in slices.items()})


if __name__ == "__main__":
    train(*parse_run(__doc__, with_rung=True))
