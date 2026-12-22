"""Batch whole scenes, keeping supervision separate from the geometry."""

from collections import Counter
from dataclasses import dataclass
import numpy as np
import torch
from .reconnect_ranking import SiteRanking


@dataclass
class Event:
    info: dict
    x: dict
    y: dict
    nb: np.ndarray

    def __len__(self):
        return len(self.x["centers"])


def centered(x):
    centers = x["centers"]
    offset = centers - centers.mean(axis=1, keepdims=True)
    return x["xyz"] - offset[:, None, :, None, :].astype(np.float32)


def term_weights(items):
    """Unit mass per active neuron, then per event. Rank pairs share their reference's mass."""
    weights = {}
    for term, mask in [("w_edge", "edge_mask"), ("w_site", "site_mask"), ("w_rank", "rank")]:

        def active(e):
            return len(e.y[mask]) > 0 if mask == "rank" else e.y[mask].any()

        counts = Counter(e.info["body"] for e in items if active(e))
        vectors = []
        for e in items:
            raw = e.y[mask]
            if not active(e):
                vectors.append(np.zeros(len(raw) if mask == "rank" else raw.shape))
                continue
            if mask == "rank":
                target = e.y["target"][raw[:, 0]]
                if (target < 0).any():
                    raise ValueError("Missing reference ID for a ranked positive")
                _, code, n = np.unique(target, return_inverse=True, return_counts=True)
                raw = 1 / n[code]
            vectors.append(raw / raw.sum() * len(items) / (len(counts) * counts[e.info["body"]]))
        weights[term] = np.concatenate(vectors).astype(np.float32)
    return weights


def rotations(n, rng):
    """Roll in the mesh xy plane, optionally reversing z. Same transform throughout an event."""
    angle = rng.uniform(0, 2 * np.pi, n)
    c, s = np.cos(angle), np.sin(angle)
    zero = np.zeros(n)
    return (
        np.stack([c, -s, zero, s, c, zero, zero, zero, rng.choice([-1, 1], n)], axis=-1)
        .reshape(n, 3, 3)
        .astype(np.float32)
    )


class Packed:
    """Keep point samples on device, reindex ragged neighborhoods and pairs per batch."""

    def __init__(self, items, device, training, *, site_rank=None, tie=0.0):
        self.items = [e for e in items if len(e)]
        self.device = device
        self.training = training
        self.sizes = np.array(list(map(len, self.items)))
        self.starts = np.cumsum(self.sizes) - self.sizes
        arrays = {
            name: np.concatenate([e.x[name] for e in self.items]) for name in ("centers", "pieces")
        }
        arrays["centers"] = arrays["centers"].astype(np.float32)
        if training:
            arrays.update(term_weights(self.items))
            for key, name in [("labels", "y_edge"), ("delta", "delta")]:
                arrays[key] = np.concatenate([e.y[name] for e in self.items]).astype(np.float32)
        self.fields = {
            name: torch.as_tensor(v, device=device)
            for name, v in arrays.items()
            if name != "w_rank"
        }
        self.xyz = torch.empty((int(self.sizes.sum()), 3, 2, 512, 3), device=device)
        for e, pos in zip(self.items, self.starts):
            self.xyz[pos : pos + len(e)] = torch.from_numpy(centered(e.x))
            del e.x["xyz"]
        if training:
            self.rank_weight = arrays["w_rank"]
            self.rank_start = np.cumsum([0] + [len(e.y["rank"]) for e in self.items])
            self.site_rank = (
                SiteRanking(self.items, site_rank, tie, self.rank_weight, self.rank_start)
                if site_rank is not None and site_rank["share"]
                else None
            )

    def groups(self, cfg, rng=None):
        order = np.arange(len(self.items))
        if rng is not None:
            rng.shuffle(order)
        buf, size = [], 0
        for i in order:
            if buf and (
                len(buf) >= cfg["batch_events"] or size + self.sizes[i] > cfg["batch_edges"]
            ):
                yield buf
                buf, size = [], 0
            buf.append(i)
            size += self.sizes[i]
        if buf:
            yield buf

    def batch(self, ids, repeat, matrix=None):
        def tensor(v):
            return torch.as_tensor(v, device=self.device)

        n = self.sizes[ids]
        start = np.cumsum(n) - n
        part = np.repeat(np.arange(len(ids)), n)
        idx = tensor(np.arange(n.sum()) + (self.starts[ids] - start)[part])
        b = {k: v[idx] for k, v in self.fields.items()}
        b["xyz"] = self.xyz[idx, tensor(np.broadcast_to(repeat, len(ids))[part])]
        b["nb"] = tensor(
            np.concatenate(
                [
                    np.where(self.items[i].nb < 0, -1, self.items[i].nb + 2 * s)
                    for i, s in zip(ids, start)
                ]
            ).astype(np.int64)
        )
        b["events"] = len(ids)
        if self.training:
            b["rank"] = tensor(
                np.concatenate([self.items[i].y["rank"] + s for i, s in zip(ids, start)])
            )
            b["w_rank"] = tensor(
                np.concatenate(
                    [self.rank_weight[self.rank_start[i] : self.rank_start[i + 1]] for i in ids]
                )
            )
            if self.site_rank is not None:
                b["site_rank"] = self.site_rank.batch(ids, start, self.device)
        if matrix is not None:
            rotation = tensor(matrix[part])
            for name in ("xyz", "centers", "delta"):
                raw = b[name]
                b[name] = torch.bmm(raw.reshape(len(raw), -1, 3), rotation).view_as(raw)
        return b
