"""Enumerate visible bridges and evaluate the best achievable site error separately."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def candidate_pairs(forest, radius_um=10.0, min_nodes=5, nearest_only=False):
    """Yield unordered row pairs. A tip may reach every node of a different fragment."""
    if not np.isfinite(radius_um) or radius_um <= 0 or min_nodes < 1:
        raise ValueError("expected positive radius and minimum fragment size")
    sizes = np.bincount(forest.comp)
    sources = np.flatnonzero((forest.degree == 1) & (sizes[forest.comp] >= min_nodes))
    tree = cKDTree(forest.xyz)
    candidates = set()
    for a in sources:
        rows = tree.query_ball_point(forest.xyz[a], radius_um)
        best = {}
        for b in rows:
            target = forest.comp[b]
            if target == forest.comp[a]:
                continue
            if nearest_only:
                gap = np.linalg.norm(forest.xyz[a] - forest.xyz[b])
                best[target] = min(best.get(target, (np.inf, b)), (gap, b))
            else:
                candidates.add((min(a, b), max(a, b)))
        for _, b in best.values():
            candidates.add((min(a, b), max(a, b)))
    return np.array(sorted(candidates), dtype=np.int64).reshape(-1, 2)


def best_site_error(forest, candidates, reference):
    """Smallest maximum cable error over both orientations, or infinity for a missed pair."""
    pairs = np.asarray(candidates)
    refs = np.asarray(reference)
    for v in [pairs, refs]:
        if v.size and (v.dtype.kind not in "ui" or v.min() < 0 or v.max() >= len(forest.xyz)):
            raise ValueError("expected valid integer node rows")
    pairs = pairs.astype(np.int64).reshape(-1, 2)
    refs = refs.astype(np.int64).reshape(-1, 2)
    if np.any(forest.comp[refs[:, 0]] == forest.comp[refs[:, 1]]):
        raise ValueError("reference must join different fragments")
    graph = csr_matrix((forest.edge_len(), forest.edges()), shape=(len(forest.xyz),) * 2)
    errors = []
    for ref in refs:
        d1, d2 = dijkstra(graph, directed=False, indices=ref)
        a, b = pairs.T
        err = np.minimum(np.maximum(d1[a], d2[b]), np.maximum(d1[b], d2[a]))
        errors.append(err.min(initial=np.inf))
    return np.asarray(errors)
