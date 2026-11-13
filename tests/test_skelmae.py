"""Toy skeletons for the skeleton-mae tokenizer and crop. Lengths in µm; step 0.125, 4 nodes per token."""
import numpy as np
import pytest

from neuromend.skeleton_fragments import fragments_from_parent
from neuromend.skelmae import collinear, crop, prepare, remove_soma, reroot_at_tips, resample, tokenize

STEP, K, FLOOR = 0.125, 4, 0.004
CFG = dict(step_um=STEP, nodes_per_token=K, radius_floor_um=FLOOR, soma_exclude_radii=1.0)


def _frags(xyz, parent, radius=0.1):
    xyz = np.array(xyz, float)
    return fragments_from_parent(xyz, np.full(len(xyz), radius), np.array(parent, np.int64))


def _line(xs):
    return _frags([(x, 0, 0) for x in xs], [-1] + list(range(len(xs) - 1)))


def _tokens(f):
    r, src_edge, s, near = resample(f, STEP)
    return r, tokenize(r, K, FLOOR, s), src_edge, s


Y = dict(xyz=[(0, 0, 0), (0.5, 0, 0), (1, 0, 0), (0.5, 0.5, 0)], parent=[-1, 0, 1, 1])  # root tip, branch node, two tips


def test_straight_line_offsets_and_padding():
    r, tok, _, _ = _tokens(_line([0, 0.5, 1.0, 1.5]))
    assert len(r.xyz) == 13 and np.allclose(r.edge_len(), STEP)             # 12 equal intervals
    assert tok.feat.shape == (4, K, 4) and tok.center.shape == (4, 3)
    assert np.allclose(tok.feat[:3, :, 0], [-0.1875, -0.0625, 0.0625, 0.1875])  # equal offsets on one axis
    assert np.allclose(tok.feat[:3, :, 1:3], 0) and np.allclose(tok.feat[:3, :, 3], np.log(0.1))
    assert np.allclose(tok.center[:, 0], [0.1875, 0.6875, 1.1875, 1.5])
    assert tok.k.tolist() == [0, 1, 2, 3] and tok.prev.tolist() == [-1, 0, 1, 2] and (tok.path == 0).all()
    # the tail: one valid node, the rest padded and zero
    assert tok.valid[3].tolist() == [True, False, False, False] and tok.valid[:3].all()
    assert np.all(tok.feat[3] == [[0, 0, 0, np.log(0.1)]] + [[0, 0, 0, 0]] * 3)
    assert tok.node[3].tolist() == [12, -1, -1, -1]
    # center + offsets give the node coordinates back
    assert np.allclose((tok.center[:, None] + tok.feat[..., :3])[tok.valid], r.xyz[tok.node[tok.valid]])


def test_interval_count_ignores_rounding():
    f = _line([0, 0.1, 0.2, 0.3])                # 0.1 + 0.1 + (0.3 - 0.2) is not exactly 3 * 0.1
    r, _, _, _ = resample(f, 0.1)
    assert len(r.xyz) == 4
    r, tok, _, _ = _tokens(_line([0, 0.6]))      # 5 intervals -> 6 nodes -> 4 + 2
    assert len(r.xyz) == 6 and np.allclose(r.edge_len(), 0.12)
    assert tok.valid.tolist() == [[True] * 4, [True, True, False, False]]


def test_y_shares_the_branch_node():
    r, tok, _, _ = _tokens(_frags(**Y))
    assert len(r.xyz) == 13 and r.n_comp == 1
    b = int(np.flatnonzero(r.degree == 3)[0])    # one branch node, not one copy per path
    assert (r.degree == 3).sum() == 1 and np.allclose(r.xyz[b], [0.5, 0, 0])
    assert len(tok.k) == 6 and len(set(tok.path.tolist())) == 3
    has_b = np.flatnonzero((tok.node == b).any(1))
    parent_last, child_a, child_b = has_b
    assert tok.prev[parent_last - 1] == -1 and tok.k[parent_last] == 1      # parent path: 5 nodes, the branch node is its tail
    assert tok.node[parent_last].tolist() == [b, -1, -1, -1]
    for c in (child_a, child_b):                                              # first token of each child path starts with it
        assert tok.k[c] == 0 and tok.node[c, 0] == b and tok.prev[c] == parent_last
    assert tok.path[child_a] != tok.path[child_b] != tok.path[parent_last]


def test_s_on_a_y():
    _, tok, _, _ = _tokens(_frags(**Y))
    # per path: nodes at 0, .125, .25, .375 from its start, then its end node alone
    assert np.allclose(tok.s, [0.1875, 0.5, 0.6875, 1.0, 0.6875, 1.0])
    f = _frags([(0, 0, 0), (0.3, 0, 0), (0.3, 0.3, 0)], [-1, 0, 1])           # a corner: s follows the original cable
    r, _, s, near = resample(f, 0.25)
    assert np.allclose(s, [0, 0.2, 0.4, 0.6]) and r.edge_len().sum() < 0.6
    assert near.tolist() == [0, 2, 3]                                         # the corner at 0.3 is nearest to the node at 0.4


def test_reroot_at_tip():
    f = _frags([(x, 0, 0) for x in range(5)], [1, 2, -1, 2, 3])               # the root has degree 2
    with pytest.raises(ValueError):
        resample(f, STEP)
    g, n = reroot_at_tips(f)
    assert n == 1 and g.parent.tolist() == [-1, 0, 1, 2, 3]                   # the tip with the lowest index
    assert reroot_at_tips(g) == (g, 0)                                        # a root that is a tip stays
    f = _frags([(0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 1, 0)], [1, -1, 1, 1])   # the root is a branch point
    g, n = reroot_at_tips(f)
    assert n == 1 and g.parent.tolist() == [-1, 0, 1, 1]


def test_components_one_node_zero_length_and_bad_radius():
    xyz = [(0, 0, 0), (1, 0, 0),                       # A: 1 µm
           (0, 5, 0), (0, 5, 0), (0.25, 5, 0),         # B: a zero-length edge, then 0.25 µm
           (9, 9, 9),                                  # one node: no token
           (3, 3, 3), (3, 3, 3)]                       # C: a path of zero length
    f = _frags(xyz, [-1, 0, -1, 2, 3, -1, -1, 6])
    f.radius[1] = 0.0
    r, tok, _, _ = _tokens(f)
    assert len(r.xyz) == 9 + 3 + 1 + 2 and r.n_comp == 4
    assert np.isfinite(tok.feat).all() and np.isfinite(tok.center).all() and np.isfinite(tok.s).all()
    assert np.bincount(tok.comp).tolist() == [3, 1, 1]                        # A: 9 nodes -> 3 tokens; B, C: one each; none for (9, 9, 9)
    assert tok.valid.sum(1).tolist() == [4, 4, 1, 3, 2]
    assert tok.feat[2, 0, 3] == np.log(FLOOR)                                 # r = 0 at the end of A
    assert np.all(tok.feat[4, :, :3] == 0)

    one = _frags([(1, 2, 3)], [-1])
    r, tok, _, _ = _tokens(one)
    assert len(r.xyz) == 1 and tok.feat.shape == (0, K, 4) and len(crop(tok, np.zeros(3), 8.0, 0.25).idx) == 0


def test_collinear_tokens():
    f = _line([0, 0.5, 1.0])
    _, tok, src_edge, s = _tokens(f)
    # 0..0.375 lies on the first edge, 0.5..0.875 on the second (it starts on an original node); 1.0 is a padded tail
    assert collinear(tok, src_edge, s, f).tolist() == [True, True, False]
    f = _line([0, 0.3, 1.0])
    _, tok, src_edge, s = _tokens(f)
    assert collinear(tok, src_edge, s, f).tolist() == [False, True, False]   # 0..0.375 passes the node at 0.3
    f = _frags(**Y)
    _, tok, src_edge, s = _tokens(f)
    assert collinear(tok, src_edge, s, f).tolist() == [True, False, True, False, True, False]  # also on the child paths


def test_remove_soma():
    #  0 - 1 - 2 - 3 - 4   trunk and arm A along x;  2 - 5 - 6   arm B along y
    xyz = [(0, 0, 0), (0.5, 0, 0), (1, 0, 0), (1.5, 0, 0), (2, 0, 0), (1, 0.5, 0), (1, 1, 0)]
    f = _frags(xyz, [-1, 0, 1, 2, 3, 2, 5])
    none = np.zeros(7, bool)
    g, boundary, orig = remove_soma(f, none)                                  # no annotation: nothing removed
    assert len(g.xyz) == 7 and not boundary.any() and orig.tolist() == list(range(7))

    region = none.copy()
    region[2] = True                                                          # the branch node goes: three pieces
    g, boundary, orig = remove_soma(f, region)
    assert g.n_comp == 3 and orig.tolist() == [0, 1, 3, 4, 5, 6]
    assert boundary.tolist() == [False, True, True, False, True, False] and (g.degree == 1).all()

    # soma sphere over arm A: the branch node keeps degree 2 and lies inside a path
    p = prepare(f, CFG, (np.array([2.0, 0, 0]), 0.6))
    assert p.stats["soma_nodes"] == 2 and p.stats["boundary_nodes"] == 1 and p.stats["boundary_tips"] == 0
    assert np.isclose(p.stats["soma_cable_um"], 1.0) and p.stats["n_tokens"] == 5  # 2 µm left: 17 nodes
    flagged = np.flatnonzero(p.tok.soma_boundary)
    assert flagged.tolist() == [2] and np.allclose(p.frags.xyz[p.tok.node[2, 0]], [1, 0, 0])
    assert not prepare(f, CFG, None).tok.soma_boundary.any()


def test_crop():
    # a U: out along x for 20 µm, over by 1 µm, and back. The two arms are joined only outside the ball
    f = _frags([(0, 0, 0), (20, 0, 0), (20, 1, 0), (0, 1, 0)], [-1, 0, 1, 2])
    _, tok, _, _ = _tokens(f)
    x0, radius, scale = np.array([0, 0.5, 0]), 8.0, 0.25
    c = crop(tok, x0, radius, scale)
    assert 0 < len(c.idx) < len(tok.k) and (np.linalg.norm(c.center, axis=1) <= 1).all()
    assert np.allclose(c.center * radius + x0, tok.center[c.idx])
    assert np.allclose(c.feat[..., :3] * scale, tok.feat[c.idx][..., :3]) and np.all(c.feat[..., 3] == tok.feat[c.idx][..., 3])
    # prev points into the crop, at the same token as in the whole neuron
    inner = c.prev >= 0
    assert np.array_equal(c.idx[c.prev[inner]], tok.prev[c.idx[inner]])
    # two pieces of one component: the root's piece, and the piece that re-enters the ball
    top = np.flatnonzero(~inner)
    assert len(top) == 2 and len(set(c.comp.tolist())) == 1
    assert tok.prev[c.idx[top]].tolist()[0] == -1 and tok.prev[c.idx[top[1]]] >= 0
    # crop_boundary: where the first arm leaves the ball and where the second arm enters it; not the root, not the tip
    assert np.flatnonzero(c.crop_boundary).tolist() == [top[1] - 1, top[1]]
    assert not c.crop_boundary[0] and not c.crop_boundary[-1]
    # a ball that holds everything cuts nothing
    c = crop(tok, x0, 100.0, scale)
    assert len(c.idx) == len(tok.k) and not c.crop_boundary.any() and np.array_equal(c.prev, tok.prev)


def test_crop_token_limit():
    _, tok, _, _ = _tokens(_line([0, 10]))       # 81 nodes -> 21 tokens, centers at 0.1875 + 0.5 k (the last one at 10)
    x0, scale = np.array([5.0, 0, 0]), 0.25
    free = crop(tok, x0, 8.0, scale)
    assert len(free.idx) == 21 and free.n_inside == 21 and free.radius_eff == 8.0
    for n in (21, 50):                           # a limit that is not reached changes nothing
        c = crop(tok, x0, 8.0, scale, n)
        assert all(np.array_equal(getattr(c, k), getattr(free, k)) for k in ("idx", "prev", "crop_boundary", "feat", "center"))
        assert c.radius_eff == 8.0 and c.n_inside == 21
    c = crop(tok, x0, 8.0, scale, 5)             # the 5 nearest: centers 4.1875 .. 6.1875
    assert c.idx.tolist() == [8, 9, 10, 11, 12] and c.n_inside == 21 and np.isclose(c.radius_eff, 1.1875)
    assert c.prev.tolist() == [-1, 0, 1, 2, 3] and c.crop_boundary.tolist() == [True, False, False, False, True]
    assert np.allclose(c.center[:, 0] * 8.0 + 5.0, tok.center[c.idx, 0])     # still divided by the 8 µm radius
    # tokens 9 and 10 are both 0.25 µm from x0: the lower index is kept
    c = crop(tok, np.array([4.9375, 0, 0]), 8.0, scale, 1)
    assert c.idx.tolist() == [9] and c.radius_eff == 0.25 and c.crop_boundary.tolist() == [True]
    assert crop(tok, np.array([4.9375, 0, 0]), 8.0, scale, 2).idx.tolist() == [9, 10]
