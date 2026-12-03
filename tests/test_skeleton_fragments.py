"""Toy skeleton fragments: a trunk along x, its continuation after a 2 µm gap, and a side branch 1 µm off the trunk."""

import numpy as np

from neuromend.skeleton_fragments import baseline_gaps, load_fragments, outward_dir


def _swc(tmp_path):
    rows, nid = [], 1

    def line(pts):
        nonlocal nid
        for k, (x, y, z) in enumerate(pts):
            rows.append(f"{nid} {x} {y} {z} 0.1 {-1 if k == 0 else nid - 1}")
            nid += 1

    line([(x, 0, 0) for x in range(11)])  # trunk, 11 nodes
    line([(x, 0, 0) for x in range(12, 18)])  # continuation, 6 nodes: tip-tip gap of 2
    line([(5, y, 0) for y in range(1, 5)])  # side branch, 4 nodes: tip-side gap of 1
    path = tmp_path / "toy.swc"
    path.write_text("\n".join(rows))
    return str(path)


def test_components_and_gaps(tmp_path):
    f = load_fragments(_swc(tmp_path), voxel_um=1.0)
    assert f.n_comp == 3
    assert np.bincount(f.comp).tolist() == [11, 6, 4]
    assert np.allclose(f.comp_cable(), [10, 5, 3])

    big, small, D = baseline_gaps(f)
    gaps = sorted(
        zip(
            np.linalg.norm(f.xyz[big] - f.xyz[small], axis=1).round(6),
            f.degree[big],
            f.degree[small],
        )
    )
    assert gaps == [
        (1.0, 2, 1),
        (2.0, 1, 1),
    ]  # side branch hangs on the trunk's side; continuation is tip-tip
    assert np.isclose(D[0, 1], 2.0) and np.isclose(D[0, 2], 1.0)


def test_outward_dir(tmp_path):
    f = load_fragments(_swc(tmp_path), voxel_um=1.0)
    tip = int(np.flatnonzero((f.comp == 0) & (f.xyz[:, 0] == 10))[0])
    assert np.allclose(outward_dir(f, tip, 3.0), [1, 0, 0])
    assert np.isnan(outward_dir(f, tip - 1, 3.0)).all()  # not a tip


def test_coincident_fragments_still_receive_a_bridge():
    from neuromend.skeleton_fragments import fragments_from_parent

    f = fragments_from_parent(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]), np.ones(3), np.full(3, -1)
    )
    left, right, costs = baseline_gaps(f)
    assert len(left) == 2
    assert sorted(costs[left, right]) == [0.0, 3.0]


def test_missing_parent_ids_are_rejected(tmp_path):
    import pytest

    path = tmp_path / "bad.swc"
    path.write_text("1 3 0 0 0 1 -1\n2 3 1 0 0 1 9\n")
    with pytest.raises(ValueError, match="parent"):
        load_fragments(path, 1)


def test_cycle_and_duplicate_id_rejected(tmp_path):
    import pytest

    path = tmp_path / "malformed.swc"
    for content, expected in [
        ("1 3 0 0 0 1 2\n2 3 1 0 0 1 1\n", "cycle"),
        ("1 3 0 0 0 1 -1\n1 3 1 0 0 1 -1\n", "unique"),
    ]:
        path.write_text(content)
        with pytest.raises(ValueError, match=expected):
            load_fragments(path, 1)


def test_tree_cost_matches_independent_block_search():
    from neuromend.skeleton_fragments import fragments_from_parent
    from neuromend.tip_mst import tip_forests

    for seed in range(8):
        rng = np.random.default_rng(seed)
        nodes = rng.normal(size=(21, 3))
        parent = np.arange(21) - 1
        parent[::3] = -1
        f = fragments_from_parent(nodes, np.ones(21), parent)
        left, right, d = baseline_gaps(f)
        rows, _, _, _ = tip_forests(
            f.xyz, f.comp, f.neighbors(), lookback_um=1, penalty_um=0, pair_block=2
        )
        assert len(left) == len(rows) == 6
        assert np.isclose(d[f.comp[left], f.comp[right]].sum(), sum(w for a, b, w in rows))
