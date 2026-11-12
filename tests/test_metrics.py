"""score_edges on hand-cut toy skeletons (node spacing 0.5 µm)."""

import numpy as np

from neuromend.fracture import BreakEnd, Fracture, FractureResult
from neuromend.metrics import score_edges
from neuromend.skeleton_fragments import fragments_from_parent


def _cut(xyz, parent, cuts):
    """Delete each node set of `cuts`; one fracture per set, its break ends = the surviving neighbours."""
    xyz, parent = np.asarray(xyz, float), np.asarray(parent)
    gone = np.zeros(len(xyz), bool)
    gone[[v for S in cuts for v in S]] = True
    orig = np.flatnonzero(~gone)
    new = np.cumsum(~gone) - 1
    par = np.where((parent >= 0) & ~gone[np.maximum(parent, 0)], new[np.maximum(parent, 0)], -1)[
        orig
    ]
    frags = fragments_from_parent(xyz[orig], np.full(len(orig), 0.1), par)
    fractures = []
    for S in cuts:
        ends = sorted(
            {int(parent[v]) for v in S if parent[v] >= 0 and not gone[parent[v]]}
            | {int(v) for v in np.flatnonzero(np.isin(parent, S)) if not gone[v]}
        )
        fractures.append(
            Fracture(
                "mid" if len(ends) == 2 else "junction",
                0,
                1.0,
                1.0,
                np.array(S),
                [BreakEnd(e, int(frags.comp[new[e]]), "tip") for e in ends],
                [],
                np.zeros((0, 3)),
            )
        )
    res = FractureResult(frags, orig, np.zeros(len(orig), np.int64), fractures, 0.0, 0, {}, {})
    return res, lambda *nodes: new[list(nodes)]


def _line(n):
    return [(0.5 * i, 0, 0) for i in range(n)], [-1] + list(range(n - 1))


def test_one_cut():
    res, ix = _cut(*_line(30), [[10, 11]])  # fragments 0..9 (4.5 µm) and 12..29 (8.5 µm, the root)

    def cls(frag):
        return {r["cls"]: r for r in frag if r["cls"] != "root"}

    frac, frag, _, row = score_edges(res, ix(9), ix(12), 1.0)  # the true edge
    assert frac[0]["partner_ok"] and frac[0]["site_ok"] and frac[0]["site_err_max"] == 0
    assert np.isclose(frac[0]["end_dist_min"], 1.5)
    assert list(cls(frag)) == ["right"] and row["reversed_um"] == 0
    assert np.isclose(row["cable_nonroot_um"], 4.5)

    frac, frag, _, row = score_edges(
        res, ix(9), ix(29), 1.0
    )  # lands on the far end of the root fragment
    assert (
        frac[0]["partner_ok"]
        and not frac[0]["site_ok"]
        and np.isclose(frac[0]["site_err_max"], 8.5)
    )
    assert list(cls(frag)) == ["wrong_site"] and row["reversed_um"] == 0
    assert np.isclose(row["wrong_site_um"], 4.5)

    frac, frag, _, row = score_edges(
        res, ix(0), ix(12), 1.0
    )  # the small fragment is attached by its far end
    assert not frac[0]["site_ok"] and np.isclose(row["reversed_um"], 4.5)

    frac, frag, _, row = score_edges(
        res, ix(8), ix(13), 1.0
    )  # 0.5 µm off on both sides: inside the tolerance
    assert frac[0]["site_ok"] and np.isclose(row["reversed_um"], 0.5)

    frac, frag, _, row = score_edges(res, [], [], 1.0)  # nothing proposed
    assert (
        not frac[0]["partner_ok"]
        and list(cls(frag)) == ["unattached"]
        and np.isclose(row["unattached_um"], 4.5)
    )


def test_wrong_fragment_and_downstream():
    # X = 0..9 (4.5 µm), Y = 12..24 (6 µm), Z = 27..44 (8.5 µm, root); truth Z–Y–X
    res, ix = _cut(*_line(45), [[10, 11], [25, 26]])
    frac, frag, edge, row = score_edges(
        res, ix(27, 9), ix(9, 12), 1.0
    )  # Z–X is no true pair; X–Y is, at the right site
    assert [r["partner_ok"] for r in frac] == [True, False] and [r["site_ok"] for r in frac] == [
        True,
        False,
    ]
    by_cable = {round(r["cable_um"], 1): r for r in frag}
    assert by_cable[4.5]["cls"] == "wrong_fragment" and by_cable[4.5]["reversed_um"] == 0
    assert by_cable[6.0]["cls"] == "right" and np.isclose(
        by_cable[6.0]["reversed_um"], 6.0
    )  # Y hangs below X: fully reversed
    assert (
        np.isclose(row["wrong_fragment_um"], 4.5)
        and row["wrong_site_um"] == 0
        and np.isclose(row["reversed_um"], 6.0)
    )
    assert [r["fracture"] for r in edge] == [-1, 0]


def test_junction():
    # three arms of 10 nodes from a centre node; the centre is deleted
    xyz, parent = [(0, 0, 0)], [-1]
    for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        for k in range(1, 11):
            xyz.append(tuple(0.5 * k * np.array(d)))
            parent.append(0 if k == 1 else len(xyz) - 2)
    res, ix = _cut(xyz, parent, [[0]])
    frac, frag, _, row = score_edges(
        res, ix(1, 11), ix(11, 21), 1.0
    )  # a chain through the three break ends
    assert frac[0]["n_ends"] == 3 and frac[0]["partner_ok"] and frac[0]["site_ok"]
    assert sorted(r["cls"] for r in frag) == ["right", "right", "root"] and row["reversed_um"] == 0
    frac, frag, _, row = score_edges(res, ix(1), ix(11), 1.0)  # one arm left out
    assert not frac[0]["partner_ok"] and row["n_unattached"] == 1
