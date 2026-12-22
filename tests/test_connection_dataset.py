import numpy as np
import pytest
from neuromend.connection_pairs import distinct_sites, label, ranking, support
from neuromend.connection_reference import Branches, Uncertain, patch_origin
from neuromend.nsk import NskGraph

CFG = dict(site_um=0.35, negative_um=0.72, cap_reach_um=0.35)


def row(a, b, i, j, x, y):
    q = [[x, 0.0, 0.0], [y, 0.0, 0.0]]
    return dict(pieces=[a, b], vertices=[i, j], centers=q, anchors=q, reason="ok")


def chain():
    g = [
        dict(id=0, pieces=[3, 5], caps=[0, 1], points_um=[[0, 0, 0], [0.1, 0, 0]]),
        dict(id=1, pieces=[5, 8], caps=[2, 3], points_um=[[0.2, 0, 0], [0.3, 0, 0]]),
    ]
    # 5 is a short visible middle piece; either end is close to BOTH crossings.
    d = np.full((4, 6), np.inf)
    np.fill_diagonal(d, 0.0)
    d[1, 2] = d[2, 1] = 0.1
    return g, dict(enumerate(d))


def test_positives_skip_and_wrong_site_do_not_contradict_pair_labels():
    g, d = chain()
    rows = [
        row(5, 3, 1, 0, 0.1, 0),
        row(5, 8, 2, 3, 0.2, 0.3),
        row(3, 8, 0, 3, 0, 0.3),
        row(3, 5, 4, 1, 1.0, 0.1),
        row(3, 5, 4, 1, 0.5, 0.1),
        row(5, 9, 2, 5, 0.2, 0.4),
        row(3, 5, 0, 2, 0, 0.2),
    ]
    label(rows, g, d, CFG)
    assert [r["y_edge"] for r in rows] == [1, 1, 0, 0, -1, -1, -1]
    assert [r["y_pair"] for r in rows] == [1, 1, 0, 1, 1, -1, 1]
    assert set(ranking(rows, g)) == {(0, 2), (1, 2), (0, 3)}
    assert rows[0]["points_um"] == [[0.1, 0, 0], [0, 0, 0]]
    assert rows[-1]["label"] == "unknown"
    # No rank supervision if one of the two neighbors was not proposed.
    assert not list(ranking([rows[0], rows[2]], g))


def test_no_negative_by_default_or_when_cloud_missing():
    r = row(3, 5, 0, 1, 0, 0.1)
    label([r], [], {}, CFG)
    assert r["y_edge"] == r["y_pair"] == -1
    r["reason"] = "open_crop"
    label([r], *chain(), CFG)
    assert r["y_edge"] == r["y_pair"] == -1


def test_dedup_two_sided_and_component_aware():
    x = np.array([[x, 0.0, 0.0] for x in [0.0, 0.1, 0.05, 0.4, 0.05]])
    lab = np.array([3, 5, 3, 5, 7])
    ab = np.array([[1, 0], [2, 1], [0, 3], [1, 4]])
    assert set(map(tuple, distinct_sites(x, lab, ab, 0.30))) == {(2, 1), (0, 3), (1, 4)}


def test_cap_site_on_pre_cut_path_and_ambiguous_crossings():
    v = np.array([[0.0, 0.0, -1.0], [0, 0, 1], [0.2, 0, -1], [0.2, 0, 1]])
    tri = np.array([[[-1.0, -1.0, 0], [1.0, -1.0, 0], [0.0, 1.0, 0]]])
    one = Branches(NskGraph(v, np.ones(4), np.array([[0, 1]])))
    edge, pt = one.crossing(tri, np.array([0, 0, 0.25]), 1e-8)
    assert edge == 0 and np.allclose(pt, 0)
    two = Branches(NskGraph(v, np.ones(4), np.array([[0, 1], [2, 3]])))
    with pytest.raises(Uncertain, match="no_unique"):
        two.crossing(tri, np.zeros(3), 1e-8)


def test_no_loop_or_branch_continuation():
    xyz = np.zeros((6, 3))
    n = NskGraph(xyz, np.ones(6), np.array([[0, 1], [1, 2], [2, 0], [0, 3], [3, 4], [4, 5]]))
    branches = Branches(n)
    with pytest.raises(Uncertain):
        branches.branch(1)
    assert branches.branch(4) == ([0, 3, 4, 5], [3, 4, 5])


def test_swap_requires_separate_observed_sites_and_same_component():
    from neuromend.connection_controls import match_blocks

    def event(key, offset, source, sign):
        return dict(
            key=key,
            body="10",
            family="slab",
            mode="slab",
            part="fit",
            proposal=key,
            origin_um=[offset, 0, 0],
            source_piece=source,
            candidates=[
                dict(y_edge=1, slot=key, centers=[[0, 0, 0], [0, 0, sign]], error_um=[0.0, 0.1])
            ],
        )

    cfg = dict(max_gap_ratio=2.0, min_axis_cos=0.8)
    events = [event(1, 0, 0, 0.1), event(2, 9, 0, -0.1), event(3, 1, 1, 0.1), event(4, 2, 1, 0.1)]
    pairs = list(match_blocks(events, cfg, 5.5))
    assert len(pairs) == 1 and pairs[0]["reverse"] == 1


def test_cap_support_stays_on_the_connected_surface():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.01]])
    faces = np.array([[0, 1, 2]])
    result = support(vertices, faces, [faces], [dict(caps=[0])], 2.0)
    np.testing.assert_array_equal(result[0], [0.0, 0.0, 0.0, np.inf])


def test_reader_masks_reindexes_and_hides_origin(tmp_path):
    import json
    from neuromend.connection_index import load_event

    dest = tmp_path / "bodies"
    dest.mkdir()
    r = dict(
        row(3, 5, 0, 1, 20.0, 20.1),
        slot=0,
        y_edge=1,
        y_pair=1,
        site_mask=True,
        points_um=[[20.01, 0, 0], [20.1, 0, 0]],
    )
    n = dict(row(3, 8, 0, 3, 20.0, 20.3), slot=1, y_edge=0, y_pair=0, site_mask=False)
    e = dict(key="11_test", candidates=[r, {}, n], rank=[[0, 2]])
    (dest / "11.jsonl").write_text(json.dumps(e))
    np.save(dest / "11.npy", np.zeros((2, 3, 2, 512, 3), np.float32))
    x, y = load_event(tmp_path, "11_test")
    assert not set(x) & set(y) and np.allclose(x["centers"][0, 0], 0.0)
    assert x["pieces"].tolist() == [[0, 1], [0, 2]]
    assert y["rank"].tolist() == [[0, 1]] and y["site_mask"].tolist() == [
        [True, True],
        [False, False],
    ]
    assert np.allclose(y["delta"][0, 0], [0.01, 0, 0])


def test_reference_uses_stored_patch_origin_not_the_nsk_interpolation():
    from types import SimpleNamespace

    n = NskGraph(np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]), np.ones(2), np.array([[0, 1]]))
    s = SimpleNamespace(
        edge=0, frac=0.5, length=2.0, x=0.08, y=0.0, z=0.0, radius=0.1, diameter=0.06
    )
    p, drift = patch_origin(n, s, 1.0e-5)
    np.testing.assert_array_equal(p, [0.08, 0.0, 0.0])
    assert drift == 0.08
    tri = np.array([[[-0.2, -0.2, 0], [0.2, -0.2, 0], [0, 0.2, 0]]])
    _, hit = Branches(n).crossing(tri, p, 1.0e-8)
    np.testing.assert_allclose(hit, [-0.08, 0.0, 0.0])
    s.x = 0.2
    with pytest.raises(ValueError, match="frame mismatch"):
        patch_origin(n, s, 1.0e-5)
