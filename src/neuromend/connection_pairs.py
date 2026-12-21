"""Assign supervision after the visible proposals have been fixed."""

import numpy as np
from numpy.linalg import norm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def edges(f):
    return np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)


def distinct_sites(x, labels, ab, spacing):
    """two-anchor deduplication, within each unordered piece pair."""
    keep = {}
    gap = norm(x[ab[:, 0]] - x[ab[:, 1]], axis=1)
    for i in gap.argsort(kind="stable"):
        pair = ab[i]
        if labels[pair[0]] > labels[pair[1]]:
            pair = pair[::-1]
        prev = keep.setdefault(tuple(labels[pair]), [])
        if not prev or (norm(x[np.asarray(prev)] - x[pair], axis=2).max(axis=1) >= spacing).all():
            prev.append(pair)
    return np.asarray([v for pairs in keep.values() for v in pairs], int).reshape(-1, 2)


def support(x, t, caps, groups, reach):
    """On each visible component, measure mesh-edge distance to each confirmed cap."""
    a, b = np.unique(edges(t), axis=0).T
    graph = csr_matrix((norm(x[a] - x[b], axis=1), (a, b)), shape=(len(x), len(x)))
    return {
        cap: dijkstra(
            graph, directed=False, indices=np.unique(caps[cap]), min_only=True, limit=reach
        )
        for g in groups
        for cap in g["caps"]
    }


def label(records, groups, distances, cfg):
    """Only certified single cuts and complete three-piece chains reach this function.

    A piece-level positive with a wrong site remains positive at the piece level.
    Abstain between the positive window and the negative exclusion distance.
    """
    pairs = {frozenset(g["pieces"]): g for g in groups}
    involved = set().union(*pairs)
    if groups and (
        len(pairs) != len(groups) or len(involved) != len(groups) + 1 or len(groups) > 2
    ):
        raise ValueError("Expected one link or an unbranched two-link chain")
    for r in records:
        r.update(y_edge=-1, y_pair=-1, label="unknown", target=-1, site_mask=False)
        if not groups or r["reason"] != "ok":
            continue
        pair = frozenset(r["pieces"])
        if pair not in pairs:
            if len(groups) == 2 and pair < involved:
                r.update(y_edge=0, y_pair=0, label="skip_middle")
            continue
        ref = pairs[pair]
        order = [ref["pieces"].index(k) for k in r["pieces"]]
        target = np.asarray(ref["points_um"])[order]
        raw_error = norm(np.asarray(r["anchors"]) - target, axis=1)
        error = norm(np.asarray(r["centers"]) - target, axis=1)
        r.update(y_pair=1, target=ref["id"], error_um=error.tolist())
        near, other = [], []
        for side, i in enumerate(order):
            v = r["vertices"][side]
            cap = ref["caps"][i]
            d = distances[cap][v]
            rivals = [dist[v] for j, dist in distances.items() if j != cap]
            near.append(d <= cfg["cap_reach_um"] and d < min(rivals, default=np.inf))
            other.append(d > cfg["cap_reach_um"])
        if all(near) and max(error.max(), raw_error.max()) <= cfg["site_um"]:
            r.update(y_edge=1, label="pos", site_mask=True, points_um=target.tolist())
        elif np.any(np.array(other) & (np.minimum(raw_error, error) >= cfg["negative_um"])):
            r.update(y_edge=0, label="wrong_site")


def ranking(records, groups):
    """Each negative must cross the same cut as the corresponding positive."""
    covered = {r["target"] for r in records if r["y_edge"] == 1}
    for i, p in enumerate(records):
        if p["y_edge"] != 1:
            continue
        for j, n in enumerate(records):
            if n["y_edge"] != 0:
                continue
            if n["label"] == "wrong_site" and n["target"] != p["target"]:
                continue
            if n["label"] == "skip_middle" and len(covered) != len(groups):
                continue
            yield i, j
