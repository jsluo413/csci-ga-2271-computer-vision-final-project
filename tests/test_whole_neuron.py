"""Whole-neuron checks use small deterministic disconnected graphs."""

import numpy as np
import pytest

from neuromend.whole_inputs import RawNskForest
from neuromend.whole_decode import Snap, select
from neuromend.whole_inputs import bridge_vertices, components
from neuromend.whole_score import coverage


def test_bridges_cross_groups_only_and_ignore_unrepresented():
    xyz = np.array([[x, 0.0, 0.0] for x in (0.0, 1.0, 3.0, 4.0, 9.0, 8.0, 6.0)])
    piece = np.array([0, 0, 1, 2, 3, 3, 4])
    groups = np.array([0, 0, 1, 2, -1])
    ab = bridge_vertices(xyz, piece, groups)
    assert len(ab) == 2
    assert 6 not in ab
    assert set(map(tuple, np.sort(ab, axis=1))) == {(2, 3), (3, 5)}
    assert len(bridge_vertices(xyz, piece, np.zeros(5, int))) == 0


def test_all_sites_compete_before_mst():
    # Stronger alternative on the same pair, then a triangle and a forced edge.
    ends = np.array([[1, 0], [0, 1], [0, 2], [1, 2], [-1, 0]])
    weights = np.array([1.0, -1.0, -2.0, 0.0, -10.0])
    assert select(4, ends, weights, np.array([[2, 3]])).tolist() == [2, 1]
    with pytest.raises(ValueError, match="tree"):
        select(4, ends, weights, np.empty((0, 2), int))
    with pytest.raises(ValueError, match="tree"):
        select(4, ends, weights, np.array([[0, 2]]))
    with pytest.raises(ValueError, match="finite"):
        select(4, ends, weights * np.nan, np.array([[2, 3]]))


def test_only_bridges_and_single_component():
    empty = np.empty((0, 2), int)
    assert len(select(3, empty, [], np.array([[0, 1], [1, 2]]))) == 0
    assert len(select(1, empty, [], empty)) == 0
    assert np.array_equal(components(3, empty), np.arange(3))


def test_snap_to_same_component_and_coverage_along_cable():
    # Two sites very close in space but a long path apart. IDs are not row numbers.
    xyz = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.01, 0.0], [0.0, 0.51, 0.0]]
    )
    sk = RawNskForest(xyz, np.ones(5), np.array([[0, 1], [1, 2], [3, 4]]), [20, 23, 27, 31, 34])
    pieces = np.array([[0, 1], [1, 0], [0, -1]])
    p = np.array([[xyz[2], xyz[3]], [xyz[4], xyz[0]], [xyz[2], xyz[0]]])
    ids = Snap(sk)(pieces, p)
    assert ids.tolist() == [[27, 31], [34, 20], [27, -1]]
    pair, site = coverage(sk, pieces, ids, [(0, 1, 20, 31)], 0.5)
    assert pair.tolist() == [True, True, False]
    assert site.tolist() == [False, True, False]
    assert coverage(sk, pieces, ids, [(0, 1, 20, 31), (1, 0, 31, 27)], 0.5)[1].tolist() == [
        True,
        True,
        False,
    ]


def test_final_sites_and_partner_counts():
    import pandas as pd
    from neuromend.whole_score import compare_hits

    rows = pd.read_csv("data/historical.csv")
    r = compare_hits(rows, "nsk_distance", ["context"]).loc["context"]
    assert (r.sites, r.hits, r.fixed, r.broke) == (48, 43, 2, 4)
    assert rows.context_partner.sum() == 47 and rows.nsk_distance.sum() == 45
    assert (r.improved, r.declined) == (2, 4)
    with pytest.raises(ValueError):
        compare_hits(rows.assign(context=np.nan), "nsk_distance", ["context"])
