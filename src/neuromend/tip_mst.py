"""Distance and tip-direction MSTs on cross-fragment node pairs, in µm."""

from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import DisjointSet

from .skeleton_fragments import tip_chord


def _best_pairs(xyz, tangents, left, right, penalty_um, block, *, tips_only):
    """Minimize both scores over the entire Cartesian product, in bounded blocks."""
    best = [(np.inf, -1, -1), (np.inf, -1, -1)]
    n_pairs = 0
    width = min(len(right), block)
    height = max(1, block // width)
    for i in range(0, len(left), height):
        a = left[i : i + height]
        for j in range(0, len(right), width):
            b = right[j : j + width]
            delta = xyz[b] - xyz[a, None]
            distance = np.linalg.norm(delta, axis=2)
            separated = distance > 0
            unit = delta / np.where(separated, distance, 1)[:, :, None]
            c0 = np.einsum("ik,ijk->ij", tangents[a], unit)
            c1 = -np.einsum("jk,ijk->ij", tangents[b], unit)
            # Missing chords are NaN. Use the weaker available cosine, or zero
            # when neither end has a direction. Coincident nodes have unit = 0.
            alignment = np.fmin(c0, c1)
            alignment[np.isnan(alignment)] = 0.0
            if tips_only:  # Tip-only mode excludes zero-length gaps.
                distance[~separated] = np.inf
                n_pairs += np.count_nonzero(separated)
            else:
                n_pairs += distance.size
            cost = distance + penalty_um * (1 - np.clip(alignment, -1, 1))
            for k, scores in enumerate((distance, cost)):
                x, y = np.unravel_index(scores.argmin(), scores.shape)
                best[k] = min(best[k], (float(scores[x, y]), int(a[x]), int(b[y])))
    return best, n_pairs


def fragment_mst(edges, n_components):
    groups = DisjointSet(range(n_components))
    chosen = []
    for weight, left, right, a, b in sorted(edges):
        if groups.merge(left, right):
            chosen.append((a, b, weight))
    return chosen


def tip_tangents(xyz, neighbors, lookback_um):
    """Return outward directions and the mask of usable degree-one tips."""
    deg = np.diff(neighbors[0])
    tangents = np.zeros_like(xyz, dtype=float)
    for tip in np.flatnonzero(deg == 1):
        tangents[tip] = tip_chord(xyz, tip, lookback_um, neighbors)
    return tangents, (deg == 1) & np.isclose(np.linalg.norm(tangents, axis=1), 1.0)


def fragment_pair_minima(
    xyz, comp, neighbors, *, lookback_um, penalty_um, pair_block, tips_only=False
):
    """Return both sets of minimum-weight edges, usable-tip mask and candidate count.

    Each edge holds (weight, fragment A, fragment B, vertex row A, vertex row B).
    All nodes of A compete with all nodes of B. Ties use vertex row order.
    tips_only restricts candidates to degree-one tips with nonzero gaps.
    """
    if xyz.shape != (len(comp), 3) or not np.isfinite(xyz).all():
        raise ValueError("expected finite (N, 3) coordinates")
    if lookback_um <= 0 or penalty_um < 0 or pair_block < 1:
        raise ValueError("expected positive lookback and block size and nonnegative penalty")
    tangents, usable = tip_tangents(xyz, neighbors, lookback_um)
    tangents[~usable] = np.nan
    rows = np.flatnonzero(usable) if tips_only else np.arange(len(comp))
    groups = {k: rows[comp[rows] == k] for k in np.unique(comp[rows])}
    edges = [[], []]
    n_pairs = 0
    for left, right in combinations(groups, 2):
        best, n = _best_pairs(
            xyz, tangents, groups[left], groups[right], penalty_um, pair_block, tips_only=tips_only
        )
        n_pairs += n
        if n:
            for candidates, (weight, a, b) in zip(edges, best):
                candidates.append((weight, left, right, a, b))
    return edges[0], edges[1], usable, n_pairs


def tip_forests(xyz, comp, neighbors, *, lookback_um, penalty_um, pair_block, tips_only=False):
    """Return distance and direction MSTs, usable-tip mask and eligible pair count."""
    near, directed, usable, count = fragment_pair_minima(
        xyz,
        comp,
        neighbors,
        lookback_um=lookback_um,
        penalty_um=penalty_um,
        pair_block=pair_block,
        tips_only=tips_only,
    )
    n = int(comp.max()) + 1
    return fragment_mst(near, n), fragment_mst(directed, n), usable, count
