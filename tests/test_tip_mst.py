"""Exact score minimization on an undirected graph with a cycle and an isolate."""

import numpy as np
from scipy.sparse import csr_matrix

from neuromend.tip_mst import tip_forests


def test_direction_can_choose_a_longer_pair_without_creating_tips():
    # Tip 2 is nearer to 1 but points up. Tip 5 points directly back at 1.
    xyz = np.array(
        [[-3, 0], [0, 0], [1, 0.2], [1, -1], [3, 0], [1.4, 0], [4, 4], [4, 5], [5, 5], [7, 7]]
    )
    xyz = np.column_stack([xyz, np.zeros(len(xyz))])
    a, b = np.array([[0, 1], [2, 3], [3, 4], [4, 5], [6, 7], [7, 8], [8, 6]]).T
    graph = csr_matrix((np.ones(len(a)), (a, b)), shape=(10, 10))
    graph = (graph + graph.T).tocsr()
    comp = np.repeat(range(4), [2, 4, 3, 1])
    for block in [1, 20]:
        near, direction, usable, count = tip_forests(
            xyz,
            comp,
            (graph.indptr, graph.indices),
            lookback_um=1.0,
            penalty_um=1.0,
            pair_block=block,
            tips_only=True,
        )
        assert np.flatnonzero(usable).tolist() == [0, 1, 2, 5]
        assert count == 4
        assert len(near) == len(direction) == 1
        assert near[0][:2] == (1, 2)
        assert np.allclose(direction[0], [1, 5, 1.4])


def test_two_shaft_nodes_can_win_both_scores():
    from neuromend.skeleton_fragments import fragments_from_parent

    # The two segments pass closest at degree-two nodes 1 and 4.
    xyz = np.array([[-3, 0, 0], [0, 0, 0], [3, 0, 0], [0, -3, 0.2], [0, 0, 0.2], [0, 3, 0.2]])
    skeleton = fragments_from_parent(xyz, np.ones(6), np.array([-1, 0, 1, -1, 3, 4]))
    near, direction, _, count = tip_forests(
        xyz, skeleton.comp, skeleton.neighbors(), lookback_um=1.0, penalty_um=1.0, pair_block=2
    )
    assert count == 9
    assert near == [(1, 4, 0.2)]
    assert direction == [(1, 4, 1.2)]
