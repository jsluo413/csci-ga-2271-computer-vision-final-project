"""Score partner choice, cable error and reversed branches on labeled cuts."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import DisjointSet
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order

from .fracture import FractureResult

CLASSES = ("root", "right", "wrong_site", "wrong_fragment", "unattached")


def score_edges(
    res: FractureResult,
    a: np.ndarray,
    b: np.ndarray,
    site_tol_um: float,
    D: np.ndarray | None = None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Score proposed edges against the ground truth of one fractured neuron.

    a, b: (E,) node indices in `res.frags`, the two ends of each proposed edge. The edges must form a forest over fragments.
    D:    (C, C) closest node-pair distance between fragments (`baseline_gaps`); adds d1, d2 to the fracture rows.
    Returns rows per fracture, per fragment, per edge, and one row for the neuron. Lengths in µm.
    """
    f = res.frags
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    N, C, F, E = len(f.xyz), f.n_comp, len(res.fractures), len(a)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(site_tol_um) or site_tol_um < 0:
        raise ValueError("expected parallel node arrays and a nonnegative cable tolerance")
    if np.any((a < 0) | (a >= N) | (b < 0) | (b >= N)):
        raise ValueError("proposed node index out of range")
    components = DisjointSet(range(C))
    for u, v in zip(f.comp[a], f.comp[b]):
        if not components.merge(u, v):
            raise ValueError("predicted bridges must form a forest over fragments")
    c, p = f.edges()
    el = f.edge_len()
    cable = f.comp_cable()
    rc = np.empty(C, np.int64)  # real component of each fragment
    rc[f.comp] = res.real_comp
    par, up_len = f.parent.tolist(), np.zeros(N)
    up_len[c] = el
    up_len = up_len.tolist()

    def cable_dist(u: int, v: int) -> float:
        """Cable between two nodes of one fragment."""
        seen, d, x = {}, 0.0, u
        while x >= 0:
            seen[x] = d
            d += up_len[x]
            x = par[x]
        d, x = 0.0, v
        while x not in seen:
            d += up_len[x]
            x = par[x]
        return d + seen[x]

    # truth: fragment pair -> fracture, and (fracture, fragment) -> break-end node
    pair, end = {}, {}
    for i, fr in enumerate(res.fractures):
        for e in fr.ends:
            end[i, e.frag] = int(res.index(e.node))
        for x, y in combinations(sorted(e.frag for e in fr.ends), 2):
            pair[x, y] = i

    fa, fb = f.comp[a], f.comp[b]
    labeled = rc[fa] == rc[fb]
    of = np.full(E, -1)  # fracture whose true pair the edge joins
    err = np.full((E, 2), np.nan)  # cable from each edge end to the break end of its fragment
    err_eu = np.full((E, 2), np.nan)
    for k in range(E):
        i = pair.get((min(fa[k], fb[k]), max(fa[k], fb[k])), -1)
        if i >= 0:
            of[k] = i
            ea, eb = end[i, fa[k]], end[i, fb[k]]
            err[k] = cable_dist(int(a[k]), ea), cable_dist(int(b[k]), eb)
            err_eu[k] = (
                np.linalg.norm(f.xyz[a[k]] - f.xyz[ea]),
                np.linalg.norm(f.xyz[b[k]] - f.xyz[eb]),
            )
    at_site = np.nan_to_num(err, nan=np.inf).max(1) <= site_tol_um
    gap = np.linalg.norm(f.xyz[a] - f.xyz[b], axis=1)
    edge_rows = [
        {
            "edge": k,
            "node_a": a[k],
            "node_b": b[k],
            "frag_a": fa[k],
            "frag_b": fb[k],
            "labeled": bool(labeled[k]),
            "fracture": of[k],
            "gap_um": gap[k],
            "err_a": err[k, 0],
            "err_b": err[k, 1],
            "err_eu_a": err_eu[k, 0],
            "err_eu_b": err_eu[k, 1],
        }
        for k in range(E)
    ]

    # per fracture
    frac_rows = []
    for i, fr in enumerate(res.fractures):
        ks = np.flatnonzero(of == i)
        n_pairs = len({(min(x, y), max(x, y)) for x, y in zip(fa[ks].tolist(), fb[ks].tolist())})
        ok = n_pairs >= len(fr.ends) - 1
        idx = res.index([e.node for e in fr.ends])
        frags = np.array([e.frag for e in fr.ends])
        small = frags[np.argmin(cable[frags])]
        row = {
            "fracture": i,
            "event": fr.event,
            "type": fr.type,
            "g": fr.g,
            "removed_len": fr.removed_len,
            "n_ends": len(fr.ends),
            "kinds": "|".join(sorted(e.kind for e in fr.ends)),
            "end_dist_min": min(
                np.linalg.norm(f.xyz[x] - f.xyz[y]) for x, y in combinations(idx, 2)
            ),
            "frag_small": small,
            "cable_small_um": cable[small],
            "n_edges": n_pairs,
            "partner_ok": ok,
            "site_ok": bool(ok and at_site[ks].all()),
            "site_err_max": err[ks].max() if len(ks) else np.nan,
            "site_err_eu_max": err_eu[ks].max() if len(ks) else np.nan,
        }
        if D is not None:  # nearest and second-nearest other fragment of the smallest fragment
            near = np.sort(D[small])
            row |= {"d1": near[0], "d2": near[1] if C > 2 else np.nan}
        frac_rows.append(row)

    # per fragment: root the method's forest over fragments, one root per real component
    use = labeled & (fa != fb)
    order = np.lexsort((-cable, rc))
    roots = order[np.r_[True, rc[order][1:] != rc[order][:-1]]]
    adj: dict[int, list[tuple[int, int]]] = {}
    for k in np.flatnonzero(use).tolist():
        adj.setdefault(int(fa[k]), []).append((int(fb[k]), k))
        adj.setdefault(int(fb[k]), []).append((int(fa[k]), k))
    up, parent_frag = np.full(C, -2), np.full(C, -1)  # up-link edge: -1 root, -2 unattached
    up[roots] = -1
    queue = roots.tolist()
    for x in queue:
        for y, k in adj.get(x, ()):
            if up[y] == -2:
                up[y], parent_frag[y] = k, x
                queue.append(y)
    k = np.maximum(up, 0)
    true_pair, site = np.r_[of, -1][k] >= 0, np.r_[at_site, False][k]  # padded: valid with no edges
    cls = np.where(
        up == -1,
        "root",
        np.where(
            up == -2,
            "unattached",
            np.where(~true_pair, "wrong_fragment", np.where(site, "right", "wrong_site")),
        ),
    )

    # reversed cable: orient the true and the healed skeleton from the same root nodes and compare.
    # True skeleton = surviving edges + one hub node per fracture joined to its break ends. S = a source joined to every root node.
    S = N + F
    first = np.empty(C, np.int64)
    first[f.comp[::-1]] = np.arange(N)[::-1]

    def pred(u, v):
        r, q = np.r_[c, u, first[roots]], np.r_[p, v, np.full(len(roots), S)]
        g = coo_matrix((np.ones(len(r)), (r, q)), shape=(S + 1, S + 1)).tocsr()
        return breadth_first_order(g, S, directed=False, return_predecessors=True)[1]

    hub = [(N + i, end[i, e.frag]) for i, fr in enumerate(res.fractures) for e in fr.ends]
    pt = pred(*np.array(hub, np.int64).reshape(-1, 2).T)
    ph = pred(a[use], b[use])
    if not ((pt[c] == p) | (pt[p] == c)).all():
        raise ValueError("labels do not describe a rooted forest")
    flip = (ph[c] >= 0) & (ph[p] >= 0) & ((ph[c] == p) != (pt[c] == p))
    rev = np.bincount(f.comp[c[flip]], weights=el[flip], minlength=C)

    size = np.bincount(f.comp)
    frag_rows = [
        {
            "frag": k,
            "n_nodes": size[k],
            "cable_um": cable[k],
            "cls": cls[k],
            "parent_frag": parent_frag[k],
            "up_edge": up[k],
            "reversed_um": rev[k],
        }
        for k in range(C)
    ]
    total = cable.sum()
    row = {
        "n_frag": C,
        "n_fractures": F,
        "n_edges": E,
        "n_edges_unlabeled": int((~labeled).sum()),
        "cable_um": total,
        "cable_nonroot_um": total - cable[roots].sum(),
        "reversed_um": rev.sum(),
        "n_partner_ok": sum(r["partner_ok"] for r in frac_rows),
        "n_site_ok": sum(r["site_ok"] for r in frac_rows),
    }
    row |= {f"{k}_um": cable[cls == k].sum() for k in CLASSES[1:]} | {
        f"n_{k}": int((cls == k).sum()) for k in CLASSES[1:]
    }
    return frac_rows, frag_rows, edge_rows, row
