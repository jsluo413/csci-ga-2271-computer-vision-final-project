import numpy as np
from numpy.linalg import norm
from trimesh.triangles import closest_point


def window(x, t, pieces, center, radius):
    """Keep intact faces touching the ball, including those with all vertices outside."""
    # Filter by triangle boxes before evaluating exact distance.
    tri = x[t] - center
    lo, hi = tri.min(1), tri.max(1)
    ids = np.flatnonzero(norm(np.maximum(np.maximum(lo, -hi), 0.0), axis=1) <= radius)
    if not len(ids):
        raise ValueError("Empty context")
    nearest = closest_point(tri[ids], np.zeros((len(ids), 3)))
    faces = t[ids[norm(nearest, axis=1) <= radius]]
    if not len(faces):
        raise ValueError("Empty context")
    v, idx = np.unique(faces, return_inverse=True)
    return x[v], idx.reshape(-1, 3), pieces[v]


def matched_rows(single, double, tolerance):
    """Return slots in each event's *readable* list. Require two verified neighbors."""
    a, b = [[r for r in e["candidates"] if "slot" in r] for e in (single, double)]
    if not any(r["y_edge"] == 1 for r in a):
        return "no_single_positive", None
    if len({r["target"] for r in b if r["y_edge"] == 1}) != 2:
        return "missing_chain_positive", None
    options = []
    for i, r in enumerate(a):
        if r["y_edge"] != 1:
            continue
        for j, s in enumerate(b):
            if s["label"] != "skip_middle":
                continue
            for step in (1, -1):
                err = norm(np.subtract(r["anchors"], s["anchors"][::step]), axis=1).max()
                options.append((err, i, j, step))
    if not options:
        return "no_bypass", None
    err, i, j, step = min(options)
    if err > tolerance:
        return "anchor_mismatch", None
    return "ok", (a, b, i, j, step, err)
