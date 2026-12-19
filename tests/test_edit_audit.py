from types import SimpleNamespace

import numpy as np
import pytest

from neuromend.edit_audit import candidate_swaps, replay, review_path
from neuromend.skeleton_fragments import fragments_from_parent


def graph(*pairs):
    return [SimpleNamespace(piece_a=a, piece_b=b, number=i + 1) for i, (a, b) in enumerate(pairs)]


def test_replay_tracks_removal_and_readdition_in_both_directions():
    changes = [("a", dict(added_edges=[[1, 2], [3, 4]])), ("b", dict(removed_edges=[[2, 1]]))]
    assert replay(changes) == {(3, 4): "a"}
    changes.append(("c", dict(added_edges=[[2, 1]], removed_edges=None)))
    assert replay(changes) == {(3, 4): "a", (1, 2): "c"}


def test_alternatives_exclude_supported_pairs():
    rows = graph((1, 31), (30, 31))
    assert list(candidate_swaps(rows, [(1, 30)])) == [((1, 30), [1, 2])]
    assert list(candidate_swaps(rows, [(30, 1), (31, 30)])) == [((1, 30), [1])]


def test_no_new_bridge_for_parallel_edges_or_disconnected_components():
    rows = graph((1, 2), (1, 2), (2, 3), (4, 5))
    assert not list(candidate_swaps(rows, [(1, 3), (2, 3), (1, 4), (1, 9)]))
    assert list(candidate_swaps(rows, [(3, 1)])) == [((1, 3), [3])]
    assert not list(candidate_swaps(graph((1, 2), (2, 3), (3, 4), (4, 1)), [(1, 3)]))


def test_review_path_checks_nonconsecutive_node_ids():
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0]])
    f = fragments_from_parent(xyz, np.ones(3), np.array([1, -1, 1]))
    r = SimpleNamespace(node_a=0, node_b=2, id_a=8, id_b=5, gap_nodes=1)
    np.testing.assert_array_equal(review_path(f, [8, 9, 5], r), xyz)
    with pytest.raises(ValueError, match="ID mismatch"):
        review_path(f, [5, 9, 8], r)
    r.gap_nodes = 0
    with pytest.raises(ValueError, match="path mismatch"):
        review_path(f, [8, 9, 5], r)
