import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from .connection_pairs import edges


def graph(x, faces, vertices, anchors, centers, pieces, opt, rng):
    """One query per candidate side. A visible anchor can occur with several partners.

    Only one representative per mesh vertex may send messages. Keep the candidate
    itself out of its own context (including copies at the same anchor).
    """
    v = vertices.reshape(-1)
    p = pieces.reshape(-1)
    q = centers.reshape(-1, 3)
    assert q.shape == (len(v), 3) and np.isfinite(q).all()
    if not np.allclose(x[v], anchors.reshape(-1, 3), atol=opt["tolerance_um"], rtol=0):
        raise ValueError("Mesh and anchors disagree")
    radius = opt["radius_um"]
    # Use the occurrence least shifted from its surface vertex as a context key.
    order = np.argsort(np.linalg.norm(x[v] - q, axis=1), kind="stable")
    unique, first, inv = np.unique(v[order], return_index=True, return_inverse=True)
    reps = order[first]
    ids = np.empty_like(v)
    ids[order] = inv
    if not np.array_equal(p[reps][ids], p):
        raise ValueError("An anchor belongs to two pieces")
    a, b = np.unique(edges(faces), axis=0).T
    length = np.linalg.norm(x[a] - x[b], axis=1)
    mesh = csr_matrix((length, (a, b)), shape=(len(x), len(x)))
    tree = cKDTree(q[reps])
    same, cross = opt["same"], opt["cross"]
    result = np.full((len(v), same + cross), -1, np.int32)
    # Bounded batches keep shortest-path storage independent of candidate count.
    for start in range(0, len(reps), opt["chunk"]):
        end = min(start + opt["chunk"], len(reps))
        ds = dijkstra(mesh, directed=False, indices=unique[start:end], limit=radius)[:, unique]
        for i in np.flatnonzero((ids >= start) & (ids < end)):
            d = ds[ids[i] - start]
            near = np.flatnonzero(np.isfinite(d) & (unique != v[i]))
            if np.any(p[reps[near]] != p[i]):
                raise ValueError("Mesh path crosses fragments")
            use = reps[near[d[near].argsort(kind="stable")[:same]]]
            result[i, : len(use)] = use
            pool = reps[tree.query_ball_point(q[i], radius)]
            pool = pool[(p[pool] != p[i]) & (v[pool] != v[i ^ 1])]
            if len(pool) > cross:
                pool = pool[np.linalg.norm(q[pool] - q[i], axis=1).argsort(kind="stable")]
                keep = np.sort(np.unique(p[pool], return_index=True)[1])[:cross]
                rest = np.delete(pool, keep)
                pool = np.r_[pool[keep], rng.choice(rest, cross - len(keep), replace=False)]
            result[i, same : same + len(pool)] = pool
    return result
