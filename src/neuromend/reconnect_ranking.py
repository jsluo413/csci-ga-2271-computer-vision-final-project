"""Balance certified within-piece-pair competition without changing the score inputs."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F


def _references(e, old_weight, threshold, tie):
    """One group per cut reference. Skip edges still train through the original rank term."""
    y = e.y
    rank = y["rank"]
    if not len(rank):
        return
    pos, neg = rank.T
    if not ((y["y_edge"][pos] == 1) & (y["y_edge"][neg] == 0)).all():
        raise ValueError("Ranking pairs must be certified positives and negatives")
    same = y["kind"][neg] == "wrong_site"
    target = y["target"][pos]
    if np.any(target[same] != y["target"][neg[same]]):
        raise ValueError("Wrong-site comparison crosses references")
    centers = e.x["centers"]
    gap = np.linalg.norm(centers[:, 0] - centers[:, 1], axis=-1)
    meta = e.info
    # Local/slab/control share the patch IDs, independent of whole-mesh IDs.
    bank = "patch" if meta["arm"] in ("regular", "single", "double") else "competition"
    cut = f"{meta['body']}_{bank}_{meta['proposal']}"
    for t in np.unique(target[same]):
        rows = same & (target == t)
        ip, ineg = np.unique(pos[rows]), np.unique(neg[rows])
        min_pos, min_neg = gap[ip].min(), gap[ineg].min()
        delta = min_neg - min_pos
        level = "hard" if delta < -tie else ("ambiguous" if delta <= threshold else "easy")
        yield rank[rows], dict(
            **meta,
            cut=cut,
            target=t,
            positives=len(ip),
            wrong_sites=len(ineg),
            pairs=int(rows.sum()),
            min_pos_um=min_pos,
            min_neg_um=min_neg,
            delta_um=delta,
            stratum=level,
            original_mass=old_weight[rows].sum(),
        )


def balanced_mass(table, strata):
    """Within each represented stratum, equalize neurons, cuts and then their variants."""
    if set(strata) != {"easy", "ambiguous", "hard"} or any(
        not np.isfinite(v) or v < 0 for v in strata.values()
    ):
        raise ValueError("Expected three nonnegative finite stratum weights")
    active = sum(strata[k] for k in table.stratum.unique())
    if active <= 0:
        raise ValueError("No active within-pair ranking stratum")
    bodies = table.groupby("stratum").body.transform("nunique")
    cuts = table.groupby(["stratum", "body"]).cut.transform("nunique")
    count = table.groupby(["stratum", "body", "cut"]).key.transform("size")
    return table.stratum.map(strata) / (active * bodies * cuts * count)


class SiteRanking:
    """Precompute fit-only mass and ragged pair indices once, before any augmentation."""

    def __init__(self, items, cfg, tie, old_weight, old_start):
        share = cfg["share"]
        threshold = cfg["ambiguous_um"]
        if (
            cfg["mode"] not in ("mean", "top1")
            or not 0 <= share <= 1
            or not np.isfinite(threshold)
            or not 0 <= tie <= threshold
        ):
            raise ValueError("Invalid site_rank mode, share or ambiguity threshold")
        rows, self.pairs, offsets = [], [], [0]
        for i, e in enumerate(items):
            weight = old_weight[old_start[i] : old_start[i + 1]] / len(items)
            groups = []
            for j, (pairs, metadata) in enumerate(_references(e, weight, threshold, tie)):
                groups.append(np.column_stack((np.full(len(pairs), j, int), pairs)))
                rows.append(metadata)
            self.pairs.append(np.concatenate(groups) if groups else np.empty((0, 3), int))
            offsets.append(len(rows))
        self.starts = np.array(offsets)
        if not rows:
            raise ValueError("No certified wrong-site comparisons for site_rank")
        table = self.table = pd.DataFrame(rows)
        table["balanced_mass"] = balanced_mass(table, cfg["strata"])
        # The remainder also includes partner ranking, which is absent from this site-only table.
        table["site_rank_mass"] = (1 - share) * table.original_mass + share * table.balanced_mass
        self.weight = (len(items) * table.balanced_mass).to_numpy(np.float32)
        self.count = table.pairs.to_numpy(np.int64)

    def batch(self, ids, start, device):
        """Local reference IDs remain separate even for different events with target zero."""
        pairs, weights, counts = [], [], []
        offset = 0
        for i, s in zip(ids, start, strict=True):
            a, b = self.starts[i : i + 2]
            pairs.append(self.pairs[i] + [offset, s, s])
            weights.append(self.weight[a:b])
            counts.append(self.count[a:b])
            offset += b - a
        return tuple(
            torch.as_tensor(np.concatenate(v), device=device) for v in (pairs, weights, counts)
        )


def rank_terms(score, batch, cfg):
    """Return unnormalized sums in event units. Both ablations use exactly the same fit mass."""
    rank = batch["rank"]
    base = F.softplus(score[rank[:, 1]] - score[rank[:, 0]])
    regular = (base * batch["w_rank"]).sum()
    if not cfg.get("site_rank", {}).get("share", 0):
        return regular, score.new_zeros(())
    pairs, weights, count = batch["site_rank"]
    ref = pairs[:, 0]
    values = score[pairs[:, 1:]]
    if cfg["site_rank"]["mode"] == "mean":
        terms = F.softplus(values[:, 1] - values[:, 0])
        return regular, (terms * (weights / count)[ref]).sum()
    maxima = score.new_full((len(weights), 2), -torch.inf)
    maxima.scatter_reduce_(0, ref[:, None].expand_as(values), values, reduce="amax")
    return regular, (F.softplus(maxima[:, 1] - maxima[:, 0]) * weights).sum()
