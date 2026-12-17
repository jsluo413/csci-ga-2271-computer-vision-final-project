import numpy as np
import pytest

from neuromend.flywire_swc_tips import audit, cut_degrees, kind, summary
from neuromend.skeleton_fragments import fragments_from_parent


def forest(parent):
    return fragments_from_parent(np.zeros((len(parent), 3)), np.ones(len(parent)), np.array(parent))


def test_all_crossings_cut_together():
    # Node 1 has two bridges and one remaining neighbour. Node 2 is a singleton.
    f = forest([-1, 0, 1, 1, 3, 3])
    d, ambiguous = cut_degrees(f, [(0, 1, 1, 2, 0, 2), (0, 2, 1, 3, 0, 2)])
    assert not ambiguous
    assert d.tolist() == [1, 1, 0, 2, 1, 1]
    assert kind(d[1], d[2]) == "isolated"
    assert kind(d[1], d[3]) == "one_tip"
    assert kind(2, 3) == "neither"
    assert kind(1, 1) == "tip_tip"


def test_gap_path_and_shared_boundary():
    f = forest([-1, 0, 1, 2, 3, 2, 5])
    key = (0, 1, 1, 3, 1, 2)
    d, ambiguous = cut_degrees(f, [key])
    assert not ambiguous and (d[1], d[3]) == (1, 1)
    keys = [(0, 1, 1, 3, 1, 3), (0, 2, 1, 5, 1, 3), (1, 2, 3, 5, 1, 3)]
    d, ambiguous = cut_degrees(f, keys)
    assert ambiguous == set(keys)
    assert d.tolist() == [1, 1, 0, 1, 1, 1, 1]


def test_invalid_direct_edge():
    with pytest.raises(ValueError, match="not an SWC edge"):
        cut_degrees(forest([-1, 0, 1]), [(0, 1, 0, 2, 0, 2)])


def test_cuts_use_swc_rows_and_leave_parent_links_intact(tmp_path):
    from neuromend.skeleton_fragments import load_fragments

    swc = tmp_path / "tiny.swc"
    swc.write_text("9 0 0 0 0 1 -1\n8 0 1 0 0 1 9\n30 0 2 0 0 1 8\n40 0 3 0 0 1 30\n")
    f = load_fragments(str(swc), 1.0)
    rows = audit(f, [8, 8, 3, 3])
    assert (rows[0]["node_a"], rows[0]["node_b"]) == (2, 1)
    assert rows[0]["kind"] == "tip_tip"
    np.testing.assert_array_equal(f.degree, [1, 2, 2, 1])
    assert summary(rows).crossings.to_dict() == dict(direct=1, via_gap=0)


def test_indirect_path_and_same_piece_excursion():
    f = forest([-1, 0, 1, 2, 3])
    rows = audit(f, [0, 0, -1, 1, 1])
    assert len(rows) == 1 and rows[0]["gap_nodes"] == 1
    assert summary(rows).loc["via_gap", "tip_tip"] == 1
    assert audit(f, [0, 0, -1, 0, 0]) == []
    assert summary([]).to_numpy().sum() == 0


def test_ambiguous_gap_keeps_every_boundary_pair():
    f = forest([-1, 0, 1, 2, 3, 2, 5])
    rows = audit(f, [0, 0, -1, 1, 1, 2, 2])
    assert len(rows) == 3
    assert all(r["kind"] == "ambiguous" for r in rows)
    assert summary(rows).loc["via_gap", "at_least_one_tip"] == 0


def test_isolated_end_is_separate_but_opposite_tip_still_counts():
    rows = audit(forest([-1, 0, 1]), [0, 0, 1])
    result = summary(rows).loc["direct"]
    assert result.isolated == 1 and result.at_least_one_tip == 1
    assert result.one_tip == 0


@pytest.mark.parametrize("pieces", [[0, 1], [0, 0.5, 1]])
def test_invalid_assignment(pieces):
    with pytest.raises(ValueError, match="piece ID"):
        audit(forest([-1, 0, 1]), pieces)
