import numpy as np
import pytest

from neuromend.candidates import best_site_error, candidate_pairs
from neuromend.ladder_eval import decode_body
from neuromend.skeleton_fragments import fragments_from_parent


def test_true_site_can_be_far_along_a_bent_branch():
    xyz = [[-1, 0, 0], [0, 0, 0], [0.1, 0, 0], [0.1, 2, 0], [0.4, 0, 0], [0.4, -2, 0], [0.4, -3, 0]]
    f = fragments_from_parent(xyz, np.ones(7), [-1, 0, -1, 2, 3, 4, 5])
    close = candidate_pairs(f, 1.0, min_nodes=2, nearest_only=True)
    full = candidate_pairs(f, 1.0, min_nodes=2)
    assert len(close) < len(full)
    assert best_site_error(f, close, [[1, 4]])[0] > 1
    assert best_site_error(f, full, [[4, 1]])[0] == 0
    assert np.isinf(best_site_error(f, [], [[4, 1]])[0])


def example():
    return {
        key: np.asarray(value)
        for key, value in {
            "n_comp": 3,
            "h_w": [1.0, 1.4, 1.1],
            "h_i": [0, 0, 1],
            "h_j": [1, 2, 2],
            "h_a": [0, 0, 1],
            "h_b": [1, 2, 2],
            "h_a_id": [10, 10, 11],
            "h_b_id": [11, 12, 12],
            "ep_frag": [0, 1, 2, 1],
            "ep_id": [10, 11, 12, 13],
            "ep_row": [0, 1, 2, 3],
            "c_a": [0, 0],
            "c_b": [1, 3],
            "c_d": [1.0, 1.2],
            "c_heal": [True, False],
        }.items()
    }


def test_zero_reproduces_distance_and_scores_can_change_partner_or_site():
    z = example()
    baseline = decode_body(z, None, 3)
    assert baseline == [(0, 10, 1, 11, 1.0), (1, 11, 2, 12, 1.1)]
    assert decode_body(z, [0.0, 0.0], 3) == baseline
    assert decode_body(z, [0.0, -1.0], 3)[0][3] == 13
    assert [(a, b) for a, _, b, _, _ in decode_body(z, [1.0, 1.0], 3)] == [(1, 2), (0, 2)]
    with pytest.raises(ValueError, match="finite score"):
        decode_body(z, [1.0], 3)
