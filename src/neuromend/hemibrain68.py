"""Evaluate reviewed choices using the original within-fragment cable distances."""

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import numpy as np
import pandas as pd

from .whole_score import compare_hits


class BodyGeom:
    """Cable distances inside the fragments of one NSK."""

    def __init__(self, forest, search_um):

        self.f = forest
        uv = self.f.undirected_edges
        n = len(self.f.xyz)
        w = np.linalg.norm(self.f.xyz[uv[:, 0]] - self.f.xyz[uv[:, 1]], axis=1)
        w = np.where(
            w > 0, w, 1e-12
        )  # scipy drops zero weights; only zero-length edges get a tiny one
        self.graph = coo_matrix(
            (np.r_[w, w], (np.r_[uv[:, 0], uv[:, 1]], np.r_[uv[:, 1], uv[:, 0]])), shape=(n, n)
        ).tocsr()
        self.search = search_um
        self._cache = {}

    def row(self, sid):
        return self.f.id_to_index.get(int(sid))

    def dists(self, row):
        """Cable distances from one row to all rows (inf beyond the search radius or in other fragments)."""
        if row not in self._cache:
            self._cache[row] = dijkstra(self.graph, indices=row, limit=self.search)
        return self._cache[row]

    def cable(self, sid_from, sid_to):
        """Cable distance between two sample ids (inf if in other fragments or beyond the search radius)."""
        a, b = self.row(sid_from), self.row(sid_to)
        if a is None or b is None:
            return np.inf
        return float(self.dists(a)[b])

    def euclid(self, sid_from, sid_to):
        a, b = self.row(sid_from), self.row(sid_to)
        return (
            np.inf
            if a is None or b is None
            else float(np.linalg.norm(self.f.xyz[a] - self.f.xyz[b]))
        )


def match(geom, ref, preds):
    """Best prediction (row index) joining the fragment pair of ref = (fa, na, fb, nb), with its end errors.
    Returns None when no prediction joins the pair."""
    fa, na, fb, nb = ref
    best = None
    for i, (pa, qa, pb, qb) in zip(
        preds.index, preds[["frag_a", "node_a", "frag_b", "node_b"]].to_numpy()
    ):
        if {pa, pb} != {fa, fb} or fa == fb:
            continue
        ea_node, eb_node = (qa, qb) if pa == fa else (qb, qa)
        err = (geom.cable(na, ea_node), geom.cable(nb, eb_node))
        if best is None or max(err) < max(best[1]):
            best = (i, err, (geom.euclid(na, ea_node), geom.euclid(nb, eb_node)))
    return best


def score_hemibrain(cases, ctx, pred, cfg):
    tol = cfg["site_tol_um"]
    if cfg["cable_search_um"] < tol or tol < 0:
        raise ValueError("Cable search radius must cover the scoring tolerance")
    out = []
    for r in cases.itertuples():
        geom = BodyGeom(ctx[int(r.body)]["forest"], cfg["cable_search_um"])
        p = pred[pred.body == r.body]
        opts = {
            "ref": (r.ref_frag_a, r.ref_node_a, r.ref_frag_b, r.ref_node_b),
            "other": (r.oth_frag_a, r.oth_node_a, r.oth_frag_b, r.oth_node_b),
        }
        got = {"ref": False, "other": False}
        pair = {"ref": False, "other": False}
        err = {}
        for i in p.index:  # each prediction goes to the nearer option within tolerance
            best = None
            for k, o in opts.items():
                m = match(geom, o, p.loc[[i]])
                if m is None:
                    continue
                pair[k] = True
                if max(m[1]) <= tol and (best is None or max(m[1]) < best[1]):
                    best = (k, max(m[1]))
            if best:
                got[best[0]] = True
                err[best[0]] = min(err.get(best[0], np.inf), best[1])
        result = {
            (True, False): "right",
            (False, True): "wrong",
            (True, True): "both",
            (False, False): "miss",
        }[(got["ref"], got["other"])]
        out.append(
            dict(
                case_uid=r.case_uid,
                body=r.body,
                stratum=r.stratum,
                outcome=r.outcome,
                result=result,
                ref_pair=pair["ref"],
                other_pair=pair["other"],
                ref_err_um=err.get("ref", np.nan),
                other_err_um=err.get("other", np.nan),
                heal_correct=r.heal_correct,
            )
        )
    return pd.DataFrame(out)


def eligible(geom, frags, nodes, r, tol):
    """Per-slot support for the correct option, accounting for overlapping tolerances."""

    def errors(tag):
        fa, fb, na, nb = [
            int(getattr(r, tag + "_" + s)) for s in ("frag_a", "frag_b", "node_a", "node_b")
        ]
        err = np.full(len(frags), np.inf)
        mask = np.zeros(len(frags), bool)
        for i, j in ((0, 1), (1, 0)):
            keep = (frags[:, i] == fa) & (frags[:, j] == fb)
            mask |= keep
            pts = nodes[keep]
            err[keep] = [max(geom.cable(na, a), geom.cable(nb, b)) for a, b in pts[:, [i, j]]]
        return mask, err

    pair, ref = errors("ref")
    _, other = errors("oth")
    return pair, (ref <= tol) & (ref <= other)


def recount(df):
    methods = [
        "nsk_distance",
        "baseline_context",
        "top1_context",
        "weighted_context",
        "equal_local_local",
    ]
    return compare_hits(df, "nsk_distance", methods)


if __name__ == "__main__":
    rows = pd.read_csv("data/hemibrain.csv")
    for tol, group in rows.groupby("tol_um"):
        print(f"{tol:g} um")
        print(recount(group))
        for name, subset in group.groupby("source"):
            print(name, recount(subset).hits.to_dict())
