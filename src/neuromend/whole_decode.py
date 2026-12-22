import numpy as np
from scipy.spatial import cKDTree
from .tip_mst import fragment_mst
from .whole_inputs import components


def select(count, pairs, costs, bridges):
    """Kruskal on native hypotheses. Complete disconnected parts with precomputed bridges."""
    if not np.isfinite(costs).all() or len(costs) != len(pairs):
        raise ValueError("Expected a finite cost for every proposal")
    edges = [
        (float(c), int(a), int(b), i, i)
        for i, ((a, b), c) in enumerate(zip(np.sort(pairs, axis=1), costs))
        if a >= 0 and b >= 0
    ]
    chosen = np.array([i for i, _, _ in fragment_mst(edges, count)], int)
    result = np.vstack((pairs[chosen], bridges))
    if len(result) != count - 1 or (result < 0).any() or components(count, result).max() != 0:
        raise ValueError("Expected one tree spanning every fragment")
    return chosen


class Snap:
    """Nearest visible node within the fragment. Mesh-only sites have no signed node ID."""

    def __init__(self, sk):
        self.by_frag = {}
        for frag in range(sk.n_comp):
            rows = np.flatnonzero(sk.comp == frag)
            self.by_frag[frag] = cKDTree(sk.xyz[rows]), sk.ids[rows]

    def __call__(self, frags, points):
        ids = np.full(frags.shape, -1, dtype=np.int64)
        for frag in np.unique(frags[frags >= 0]):
            tree, source = self.by_frag[frag]
            mask = frags == frag
            ids[mask] = source[tree.query(points[mask])[1]]
        return ids
