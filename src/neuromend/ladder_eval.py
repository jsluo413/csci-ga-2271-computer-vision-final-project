"""Decode a trained candidate scorer with the same tie order as the distance baseline."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import DisjointSet


def decode_body(z, g, bound):
    """Edges (frag_a, node_a, frag_b, node_b, cost) of the minimum spanning tree over the fragments, in the scorer's
    canonical order. z = one body's npz arrays, g = (n candidates,) or None for heal."""
    k = int(z["n_comp"])
    if not np.isfinite(bound) or bound < 0:
        raise ValueError("invalid correction bound")
    if g is not None:
        g = np.asarray(g, dtype=float)
        if g.shape != z["c_d"].shape or not np.isfinite(g).all():
            raise ValueError("expected one finite score per candidate")
    if k < 2:
        return []
    w, hi, hj = z["h_w"].astype(float), z["h_i"].astype(np.int64), z["h_j"].astype(np.int64)
    ra, rb = z["h_a"].astype(np.int64), z["h_b"].astype(np.int64)  # rows, for heal's tie order
    na, nb = z["h_a_id"].astype(np.int64), z["h_b_id"].astype(np.int64)
    pair_ids = hi * k + hj
    if (
        len(pair_ids) != k * (k - 1) // 2
        or np.any(hi >= hj)
        or np.any(hi < 0)
        or np.any(hj >= k)
        or np.any(np.diff(pair_ids) <= 0)
    ):
        raise ValueError("expected a sorted complete list of fragment pairs")
    if not np.isfinite(w).all() or not np.isfinite(z["c_d"]).all():
        raise ValueError("distances must be finite")
    if len(z["c_d"]):
        ca, cb = z["c_a"], z["c_b"]
        cost = z["c_d"] if g is None else z["c_d"] + bound * np.tanh(np.asarray(g, np.float64))
        fa, fb = z["ep_frag"][ca].astype(np.int64), z["ep_frag"][cb].astype(np.int64)
        if np.any(fa >= fb) or np.any(fa < 0) or np.any(fb >= k):
            raise ValueError("candidate fragments must be in increasing order")
        pos = np.searchsorted(pair_ids, fa * k + fb)
        o = np.lexsort((~z["c_heal"], cost, pos))  # cheapest per pair; ties go to heal's pair
        first = np.r_[True, pos[o][1:] != pos[o][:-1]]
        best, p = o[first], pos[o][first]
        w[p] = cost[best]
        ra[p], rb[p] = z["ep_row"][ca[best]], z["ep_row"][cb[best]]
        na[p], nb[p] = z["ep_id"][ca[best]], z["ep_id"][cb[best]]
    groups = DisjointSet(range(k))
    out = []
    for e in np.lexsort((rb, ra, hj, hi, w)):  # = sorted((w, i, j, a, b)), as fragment_mst
        if groups.merge(int(hi[e]), int(hj[e])):
            fa, a, fb, b = int(hi[e]), int(na[e]), int(hj[e]), int(nb[e])
            if (fa, a) > (fb, b):
                fa, a, fb, b = fb, b, fa, a
            out.append((fa, a, fb, b, float(w[e])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bound-um", type=float, default=3.0)
    args = p.parse_args()
    rows = []
    with np.load(args.scores, allow_pickle=False) as archive:
        for body in archive.files:
            if not body.isdecimal():
                raise ValueError("expected numeric body keys")
            with np.load(args.data / "bodies" / f"{body}.npz", allow_pickle=False) as z:
                for a, u, b, v, cost in decode_body(z, archive[body], args.bound_um):
                    rows.append((body, a, u, b, v, -cost))
    with args.output.open("x", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["body", "frag_a", "node_a", "frag_b", "node_b", "score"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
