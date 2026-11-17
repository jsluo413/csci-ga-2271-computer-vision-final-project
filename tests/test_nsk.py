"""NSK round trip and loop edges on toy graphs."""
import numpy as np
import pytest

from neuromend import nsk
from neuromend.nsk import (NskGraph, graph_record, load_nsk_graph, loop_edge_mask, mesh_pieces, pick_seed, remove_soma_graph,
                           write_nsk)

OFF = np.array([212.3456, 187.6543, 95.4321])  # hemibrain-like offset: `to_nsk` keeps 6 significant figures
TOK = dict(swc_dir="/nonexistent", voxel_um=0.008, soma_exclude_radii=1.0, step_um=0.125, nodes_per_token=4, radius_floor_um=0.004, crop_radius_um=8.0, seed=0, n_centers=200,
           crop_loop_max_tokens=[512, None])


def ring_with_tail():
    """Square ring 0-1-2-3 of side 2 µm, tail 2-4-5 of 1.5 µm + 2.5 µm. Edges in mixed order and direction."""
    xyz = np.array([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (2, 2, 1.5), (2, 2, 4)], float) + OFF
    edges = np.array([(2, 4), (0, 1), (3, 2), (5, 4), (1, 2), (0, 3)])
    return dict(nodes=xyz, radius=np.linspace(0.05, 0.3, 6), edges=edges)


def test_roundtrip_and_loop_values(tmp_path):
    skel = ring_with_tail()
    p = str(tmp_path / "7.nsk")
    write_nsk(skel, p)
    g = load_nsk_graph(p)
    assert np.allclose(g.xyz, skel["nodes"], atol=1e-3) and np.allclose(g.radius, skel["radius"], atol=1e-6)
    # every edge comes back with the same two end points (catches an index / sample-id shift)
    key = lambda xyz, e: sorted(tuple(np.round(np.sort(xyz[list(ab)], axis=0).ravel(), 2)) for ab in e)
    assert key(g.xyz, g.edges) == key(skel["nodes"], skel["edges"])

    m = loop_edge_mask(len(g.xyz), g.edges)
    assert sorted(map(tuple, np.sort(g.edges[m], axis=1))) == [(0, 1), (0, 3), (1, 2), (2, 3)]
    r = graph_record(g, None, 1.0)
    assert (r["nodes"], r["edges"], r["components"], r["loops"], r["tips"], r["branch_nodes"]) == (6, 6, 1, 1, 1, 1)
    assert r["loop_edges"] == 4
    assert np.isclose(r["loop_cable_um"], 8.0, atol=1e-3) and np.isclose(r["cable_um"], 12.0, atol=1e-3)
    assert np.isclose(r["loop_cable_frac"], 8 / 12, atol=1e-4) and np.isclose(r["median_edge_um"], 2.0, atol=1e-3)


def test_loop_through_soma_is_not_a_loop():
    """Loop edges are taken after soma removal: a soma sphere on node 0 opens the ring."""
    s = ring_with_tail()
    g = NskGraph(s["nodes"], s["radius"], s["edges"])
    h, orig, boundary = remove_soma_graph(g, (OFF, 0.5), 1.0)
    assert orig.tolist() == [1, 2, 3, 4, 5] and len(h.edges) == 4 and boundary.tolist() == [True, False, True, False, False]
    r = graph_record(g, (OFF, 0.5), 1.0)
    assert r["loops"] == 1 and r["loop_edges"] == 0 and r["loop_cable_um"] == 0 and np.isclose(r["cable_um"], 12.0)
    # soma_exclude_radii scales the sphere: 0.5 µm * 5 reaches nodes 1 and 3 as well
    assert remove_soma_graph(g, (OFF, 0.5), 5.0)[1].tolist() == [2, 4, 5]


def test_bridge_between_two_rings_is_not_a_loop_edge():
    """Dumbbell: triangles 0-1-2 and 5-6-7 joined by the path 2-3-4-5, which is in the 2-core but is all bridges."""
    e = np.array([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 5)])
    assert loop_edge_mask(8, e).tolist() == [True] * 3 + [False] * 3 + [True] * 3


def test_tree_duplicate_edge_self_loop_and_components():
    assert not loop_edge_mask(5, np.array([(0, 1), (1, 2), (1, 3)])).any()          # tree, node 4 isolated
    assert loop_edge_mask(3, np.array([(0, 1), (1, 0), (1, 2)])).tolist() == [True, True, False]
    assert loop_edge_mask(2, np.array([(0, 0), (0, 1)])).tolist() == [True, False]
    assert loop_edge_mask(4, np.zeros((0, 2), int)).tolist() == []
    # two components, one a pure ring (no junction), one a path; a long path does not hit a recursion limit
    n = 5000
    path = np.c_[np.arange(n - 1), np.arange(1, n)]
    ring = np.array([(n, n + 1), (n + 1, n + 2), (n + 2, n)])
    m = loop_edge_mask(n + 3, np.r_[path, ring])
    assert not m[: n - 1].any() and m[n - 1:].all()


def test_loop_mask_matches_cycle_rank_on_random_graphs():
    """`loops` = K - N + components is 0 exactly when no edge is on a cycle; non-bridges agree with networkx."""
    nx = pytest.importorskip("networkx")
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(2, 40))
        e = rng.integers(0, n, (int(rng.integers(0, 50)), 2))
        e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
        G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(e.tolist())
        bridges = {tuple(sorted(b)) for b in nx.bridges(G)}
        m = loop_edge_mask(n, e)
        assert [tuple(x) not in bridges for x in e.tolist()] == m.tolist()
        assert (len(e) - n + nx.number_connected_components(G) == 0) == (not m.any())


def test_pick_seed():
    """Two pieces: 60 vertices on a line, 10 far away. No soma -> the far end of the large piece's line."""
    V = np.r_[np.c_[np.arange(60.0) ** 1.5, np.zeros(60), np.zeros(60)], np.c_[np.zeros(10), np.full(10, 900.0), np.arange(10.0)]]
    lab, size = np.r_[np.zeros(60, int), np.ones(10, int)], np.array([60, 10])
    seed, kind, skipped = pick_seed(V, lab, size, None, 50)
    assert kind == "farthest_from_centroid" and np.allclose(seed, V[59]) and skipped == 1
    seed, kind, skipped = pick_seed(V, lab, size, (np.array([0, 899.0, 3]), 2.0), 50)
    assert kind == "soma" and seed.tolist() == [0, 899.0, 3] and skipped == 0  # the piece nearest the seed is never skipped
    assert pick_seed(V, lab, size, None, 50, seed_point=V[3])[1] == "given"


def toy_mesh():
    """A triangulated strip of 2 x 30 vertices (x up to 29 µm) and a lone triangle 50 µm away: 2 pieces, 60 and 3 vertices."""
    n = 30
    V = np.r_[np.c_[np.arange(n), np.zeros(n), np.zeros(n)], np.c_[np.arange(n), np.ones(n), np.zeros(n)],
              [(0, 50, 0), (1, 50, 0), (0, 51, 0)]].astype(float)
    i = np.arange(n - 1)
    F = np.r_[np.c_[i, i + 1, i + n], np.c_[i + 1, i + n + 1, i + n], [(2 * n, 2 * n + 1, 2 * n + 2)]]
    return V, F


def test_seed_and_pieces_agree_with_neuromesh():
    """Our piece count and no-soma seed are what `_pick_seeds` (inside `build_skeleton`) does with them."""
    ms = pytest.importorskip("neuromesh.mesh_skeleton")
    _mesh_edges, _pick_seeds = ms._mesh_edges, ms._pick_seeds
    V, F = toy_mesh()
    lab, size = mesh_pieces(V, F)
    assert sorted(size.tolist()) == [3, 60]
    seed, kind, skipped = pick_seed(V, lab, size, None, 50)
    assert kind == "farthest_from_centroid" and skipped == 1 and lab[np.argmin(np.linalg.norm(V - seed, axis=1))] == np.argmax(size)
    seeds, _ = _pick_seeds(V, _mesh_edges(V, F)[0], seed, 50)
    assert np.allclose(V[seeds[0]], seed) and len(seeds) == len(size) - skipped
    # as a non-main piece, neuromesh would seed the strip at this same vertex
    seeds2, _ = _pick_seeds(V, _mesh_edges(V, F)[0], V[-1], 50)
    assert len(seeds2) == 2 and np.allclose(V[seeds2[1]], seed)


def test_generate_record_without_the_gpu_part(tmp_path, monkeypatch):
    """`generate` end to end with `skeletonize` replaced by the toy skeleton: file names and record columns."""
    V, F = toy_mesh()
    (tmp_path / "mesh").mkdir(); (tmp_path / "out").mkdir()
    (tmp_path / "mesh" / "7.obj").write_text("".join(f"v {x} {y} {z}\n" for x, y, z in V) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
    skel = ring_with_tail()
    raw = dict(skel, edges=np.r_[skel["edges"], [(4, 5)]])  # one more loop before cleaning (duplicate edge)
    monkeypatch.setattr(nsk, "skeletonize", lambda V, F, seed, cfg, sec=None: (raw, skel, skel))
    cfg = dict(TOK, mesh_dir=str(tmp_path / "mesh"), out_dir=str(tmp_path / "out"), build=dict(min_component_verts=50))
    r = nsk.generate(7, cfg, None)
    assert (tmp_path / "out" / "7.nsk").exists()
    assert (r["status"], r["seed_kind"], r["has_soma"], r["mesh_pieces"], r["mesh_pieces_skipped"]) == ("ok", "farthest_from_centroid", False, 2, 1)
    assert (r["loops_raw"], r["loops_clean"], r["loops"], r["loop_edges"]) == (2, 1, 1, 4)
    assert np.isclose(r["mesh_max_y"], 51) and np.isclose(r["nsk_min_x"], OFF[0], atol=1e-3)
    r = nsk.generate(7, cfg, (OFF, 0.5))
    assert r["seed_kind"] == "soma" and r["has_soma"] and r["loop_edges"] == 0
    r = nsk.generate(7, cfg, (OFF, 0.5), no_soma_seed=True)   # two-seed comparison: its own file, the soma is still removed
    assert (tmp_path / "out" / "7_farthest.nsk").exists() and r["seed_kind"] == "farthest_from_centroid" and r["loop_edges"] == 0 and r["mesh_pieces_skipped"] == 1


def test_single_node_skeleton(tmp_path):
    p = str(tmp_path / "1.nsk")
    write_nsk(dict(nodes=OFF[None], radius=np.array([0.1]), edges=np.zeros((0, 2), int)), p)
    g = load_nsk_graph(p)
    r = graph_record(g, None, 1.0)
    assert g.edges.shape == (0, 2) and (r["nodes"], r["edges"], r["components"], r["loops"], r["loop_edges"]) == (1, 0, 1, 0, 0)
    assert r["cable_um"] == 0 and np.isnan(r["loop_cable_frac"]) and np.isnan(r["median_edge_um"])


# ---------------------------------------------------------------- tokens of an NSK

def ring_tail_graph(order, short, tail_um=3.0):
    """Ring A(0,0) M B(2,0) J(2,2) D(0,2) in the plane z = 0, tail J -> T straight up in z.

    `short` places M so that one ring edge is the shortest and is the one cut: "AM" (M = (0.5, 0), far from the
    junction J) or "MJ" (M = (2, 1.6), the cut edge touches J). `order` lists the node names in index order.
    """
    pos = dict(A=(0, 0, 0), B=(2, 0, 0), J=(2, 2, 0), D=(0, 2, 0), T=(2, 2, tail_um), M=(0.5, 0, 0) if short == "AM" else (2, 1.6, 0))
    ring = ["A", "M", "B", "J", "D"] if short == "AM" else ["A", "B", "M", "J", "D"]
    i = {name: k for k, name in enumerate(order)}
    edges = [(i[a], i[b]) for a, b in zip(ring, ring[1:] + ring[:1])] + [(i["J"], i["T"])]
    return NskGraph(np.array([pos[k] for k in order], float) + OFF, np.full(6, 0.1), np.array(edges)), i


def expected_on_loop(p):
    """From geometry: a token holds ring cable when one of its intervals has both ends in the ring's plane.

    Its intervals: between its consecutive nodes, and the one that leads into its first node unless that node starts a path.
    """
    tok, z, par = p.tok, p.frags.xyz[:, 2] - OFF[2], p.frags.parent
    out = np.zeros(len(tok.k), bool)
    for t in range(len(tok.k)):
        nodes = tok.node[t][tok.valid[t]].tolist()
        pairs = list(zip(nodes, nodes[1:])) + ([(par[nodes[0]], nodes[0])] if tok.k[t] > 0 else [])
        out[t] = any(abs(z[a]) < 1e-9 and abs(z[b]) < 1e-9 for a, b in pairs)
    return out


def test_on_loop_is_on_the_ring_tokens_only():
    layouts = [("TABJDM", "AM", "rooted at the tail tip"), ("ATBJDM", "AM", "rooted at a cut end"),
               ("TABJDM", "MJ", "cut edge at the junction: tail and ring arm are one path")]
    for order, short, what in layouts:
        g, i = ring_tail_graph(list(order), short)
        p = nsk.prepare_nsk(g, TOK)
        f = p.frags
        root = np.flatnonzero(f.parent < 0)
        assert len(root) == 1 and p.stats["cut_edges"] == 1, what
        assert np.allclose(f.xyz[root[0]], g.xyz[i["A" if order[0] == "A" else "T"]]), what
        # the cut edge is the shortest ring edge: 3 + 8 µm of cable minus that edge is left (cutting another edge loses
        # >= 1.5 µm). `f` is resampled and cuts the corners that are no longer path ends, hence the tolerance
        assert np.isclose(f.edge_len().sum(), 11 - (0.5 if short == "AM" else 0.4), atol=0.1), what
        on, zc = p.tok.on_loop, p.tok.center[:, 2] - OFF[2]
        assert on.tolist() == expected_on_loop(p).tolist(), what
        # every token along the ring sides, not only at the corners. A token of one node is left out: the tail's last
        # token can be the junction alone, which lies in the ring's plane but holds tail cable only
        flat = (np.abs(zc) < 1e-9) & (p.tok.valid.sum(1) >= 2)
        assert on[flat].all() and flat.sum() >= 12, what
        zmin = np.where(p.tok.valid, f.xyz[np.maximum(p.tok.node, 0), 2] - OFF[2], np.inf).min(1)
        assert not on[zmin > 1e-9].any() and (zmin > 1e-9).sum() >= 5, what             # no token that lies on the tail only


def test_pure_ring_and_tree():
    """A ring without a junction: every token is on the loop. A tree: none, and no crop is skipped."""
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = NskGraph(np.c_[np.cos(a), np.sin(a), 0 * a] + OFF, np.full(12, 0.1), np.c_[np.arange(12), (np.arange(12) + 1) % 12])
    p = nsk.prepare_nsk(ring, TOK)
    assert p.stats["cut_edges"] == 1 and len(p.tok.k) > 10 and p.tok.on_loop.all()
    tree = NskGraph(ring.xyz, ring.radius, ring.edges[:-1])
    assert not nsk.prepare_nsk(tree, TOK).tok.on_loop.any()
    r = nsk.token_record(tree, 7, TOK, None)
    assert r["on_loop_tokens"] == 0 and r["crop_loop_frac_512"] == 0 and r["crop_loop_frac_nolimit"] == 0


def test_crop_with_loop_is_counted_after_the_token_limit():
    from neuromend.skelmae import crop
    g, i = ring_tail_graph(list("TABJDM"), "AM", tail_um=30.0)
    p = nsk.prepare_nsk(g, TOK)
    at = lambda z: (np.array([2, 2, z]) + OFF)[None]
    assert nsk.crop_has_loop(p, at(0.0), 8.0, None)[0]                     # on the ring
    assert not nsk.crop_has_loop(p, at(20.0), 8.0, None)[0]                # on the tail, the ring is 20 µm away
    assert nsk.crop_has_loop(p, at(6.0), 8.0, None)[0]                     # the ball reaches the ring
    assert not nsk.crop_has_loop(p, at(6.0), 8.0, 8)[0]                    # but its 8 nearest tokens are all tail
    rng = np.random.default_rng(0)
    x0 = p.frags.xyz[rng.integers(len(p.frags.xyz), size=100)] + rng.normal(0, 0.3, (100, 3))
    for N in (None, 8, 40, 10 ** 6):
        ref = [crop(p.tok, x, 8.0, 0.25, N).on_loop.any() for x in x0]
        assert nsk.crop_has_loop(p, x0, 8.0, N).tolist() == ref and 0 < sum(ref) < 100
    r = nsk.token_record(g, 7, TOK, None)
    assert 0 < r["crop_loop_frac_512"] <= r["crop_loop_frac_nolimit"] < 1 and 0 < r["on_loop_tokens"] < r["n_tokens"]


def test_soma_removal_opens_the_ring_for_the_tokens():
    g, i = ring_tail_graph(list("TABJDM"), "AM")
    p = nsk.prepare_nsk(g, TOK, (g.xyz[i["D"]], 0.5))
    assert not p.tok.on_loop.any() and p.stats["soma_nodes"] == 1 and p.stats["cut_edges"] == 0 and p.tok.soma_boundary.sum() == 2


def test_spanning_forest_duplicate_and_zero_length_edges():
    """Triangle 0-1-2 with nodes 0 and 1 at one point (a zero-length edge), a doubled bridge 2-3, a self-loop, a second component."""
    xyz = np.array([(0, 0, 0), (0, 0, 0), (1, 0, 0), (3, 0, 0), (9, 9, 9), (9, 9, 8)], float)
    e = np.array([(0, 1), (1, 2), (2, 0), (2, 3), (3, 2), (3, 3), (4, 5)])
    g = NskGraph(xyz, np.full(6, 0.1), e)
    loop = loop_edge_mask(6, e)
    assert loop.tolist() == [True, True, True, True, True, True, False]
    f, kept = nsk.spanning_forest(g, loop)
    assert kept.tolist() == [False, True, True, True, False, False, True]   # the zero-length edge is the one cut from the triangle
    assert (f.parent >= 0).sum() == 4 and f.n_comp == 2 and np.isclose(f.edge_len().sum(), 5.0)
    assert nsk.prepare_nsk(g, TOK).tok.on_loop.sum() > 0


def test_thin_two_chain_loop_is_reported(tmp_path, monkeypatch):
    """Two near-parallel chains between the junctions A and B: if neuromesh's `simplify_skeleton` merges them, the record says so."""
    ms = pytest.importorskip("neuromesh.mesh_skeleton")
    simplify_skeleton, skeleton_stats = ms.simplify_skeleton, ms.skeleton_stats
    x = np.arange(1.0, 4.0)
    nodes = np.r_[[(-2, 0, 0), (0, 0, 0), (4, 0, 0), (6, 0, 0), (0, 2, 0), (4, 2, 0)], np.c_[x, 0 * x + 0.01, 0 * x], np.c_[x, 0 * x - 0.01, 0 * x]] + OFF
    edges = np.array([(0, 1), (2, 3), (1, 4), (2, 5), (1, 6), (6, 7), (7, 8), (8, 2), (1, 9), (9, 10), (10, 11), (11, 2)])
    cln = dict(nodes=nodes, radius=np.full(len(nodes), 0.2), edges=edges)
    skel = simplify_skeleton(cln)
    lost = skeleton_stats(skel)["loops"] != 1
    V, F = toy_mesh()
    (tmp_path / "mesh").mkdir(); (tmp_path / "out").mkdir()
    (tmp_path / "mesh" / "7.obj").write_text("".join(f"v {x} {y} {z}\n" for x, y, z in V) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
    monkeypatch.setattr(nsk, "skeletonize", lambda V, F, seed, cfg, sec=None: (cln, cln, skel))
    r = nsk.generate(7, dict(TOK, mesh_dir=str(tmp_path / "mesh"), out_dir=str(tmp_path / "out"), build=dict(min_component_verts=50)), None)
    assert r["loops_clean"] == 1 and r["loops_changed_by_simplify"] == lost and (r["loops"] == 0) == lost
    assert (r["on_loop_tokens"] == 0) == lost and (r["crop_loop_frac_nolimit"] == 0) == lost
    print("simplify_skeleton merged the two chains:", lost)


def test_closed_chain_thinner_than_the_tolerance_is_dropped():
    """A chain that leaves a junction and returns to it, with every node within the tolerance of the junction
   : `simplify_skeleton` drops the loop and does not raise."""
    ms = pytest.importorskip("neuromesh.mesh_skeleton")
    simplify_skeleton, skeleton_stats = ms.simplify_skeleton, ms.skeleton_stats

    # node 1 is the junction (degree 4): tails to 0 and 2, and the closed chain 1-3-4-1, at most 0.07 um from it, tolerance 0.125 um
    nodes = np.array([[0, 0, 0], [5, 0, 0], [10, 0, 0], [5, 0.05, 0], [5, 0.05, 0.05]], float)
    edges = np.array([[0, 1], [1, 2], [1, 3], [3, 4], [4, 1]])
    cln = dict(nodes=nodes, radius=np.full(5, 0.25), edges=edges, band=None, size=None, seed_node=-1)
    assert skeleton_stats(cln)["loops"] == 1
    skel = simplify_skeleton(cln, dp_k=0.5)
    st = skeleton_stats(skel)
    assert st["loops"] == 0 and st["nodes"] == 3 and st["edges"] == 2 and st["components"] == 1
    assert (np.asarray(skel["edges"])[:, 0] != np.asarray(skel["edges"])[:, 1]).all()


def test_large_graph_keys_do_not_overflow():
    """A path of 60,000 nodes with a triangle on its last three: node index * n is above 2**31."""
    n = 60000
    xyz = np.c_[0.3 * np.arange(n), np.zeros(n), np.zeros(n)]
    xyz[-1] = xyz[-2] + (0.1, 0.25, 0)
    e = np.r_[np.c_[np.arange(n - 1), np.arange(1, n)], [(n - 3, n - 1)]]
    g = NskGraph(xyz, np.full(n, 0.1), e)
    loop = loop_edge_mask(n, e)
    assert loop.sum() == 3
    f, kept = nsk.spanning_forest(g, loop)
    assert (~kept).sum() == 1 and (f.parent >= 0).sum() == n - 1 and f.n_comp == 1
    p = nsk.prepare_nsk(g, TOK)
    assert p.stats["cut_edges"] == 1 and 1 <= p.tok.on_loop.sum() <= 4


def test_degenerate_graphs_give_no_tokens_and_no_error():
    one = NskGraph(OFF[None], np.array([0.1]), np.zeros((0, 2), np.int64))
    dots = NskGraph(OFF + np.arange(12.0).reshape(4, 3), np.full(4, 0.1), np.zeros((0, 2), np.int64))
    g, _ = ring_tail_graph(list("TABJDM"), "AM")
    for graph, soma in ((one, None), (dots, None), (g, (OFF, 100.0))):       # the last: the soma sphere holds every node
        r = nsk.token_record(graph, 7, TOK, soma)
        assert r["on_loop_tokens"] == 0 and r["n_tokens"] in (0, len(graph.xyz))
        assert r["n_tokens"] > 0 or (np.isnan(r["crop_loop_frac_512"]) and np.isnan(r["crop_loop_frac_nolimit"]) and np.isnan(r["collinear_pct"]))


def test_record_is_consistent_on_random_graphs():
    rng = np.random.default_rng(1)
    for extra in (0, 3, 40):
        n = 3000
        xyz = np.cumsum(rng.normal(0, 0.5, (n, 3)), 0)
        par = np.maximum(np.arange(n) - rng.integers(1, 4, n), 0)
        e = np.r_[np.c_[np.arange(1, n), par[1:]], rng.integers(0, n, (extra, 2))]
        g = NskGraph(xyz, np.full(n, 0.1), e)
        r = graph_record(g, None, 1.0) | nsk.token_record(g, 7, TOK, None)
        assert (r["loop_edges"] == 0) == (r["on_loop_tokens"] == 0) == (extra == 0)
        assert r["crop_loop_frac_512"] <= r["crop_loop_frac_nolimit"]


# ---------------------------------------------------------------- batch (step 4)

def _batch_cfg(tmp_path, groups):
    (tmp_path / "mesh").mkdir(); (tmp_path / "out").mkdir(); (tmp_path / "swc").mkdir()
    return dict(TOK, mesh_dir=str(tmp_path / "mesh"), out_dir=str(tmp_path / "out"), swc_dir=str(tmp_path / "swc"),
                soma_csv=str(tmp_path / "soma.csv"), batch=dict(dir=str(tmp_path / "out" / "batch"), seed=0, tag_prefix="b", groups=groups))


def test_plan_batch_covers_every_mesh_once_and_balances(tmp_path):
    cfg = _batch_cfg(tmp_path, dict(small={"mb": [0, 0.5], "tasks": 2, "workers": 3}, big={"mb": [0.5, None], "tasks": 2, "workers": 1}))
    rng = np.random.default_rng(1)
    sizes = {int(b): int(s) for b, s in zip(rng.choice(10**9, 40, replace=False) + 1, rng.integers(1, 10**6, 40))}
    for b, s in sizes.items():
        (tmp_path / "mesh" / f"{b}.obj").write_bytes(b"\0" * s)
    (tmp_path / "mesh" / "notes.obj").write_text("x")   # not a body
    t = nsk.plan_batch(cfg)
    assert sorted(t.body) == sorted(sizes) and t.body.is_unique
    assert (t[t.group == "small"].mb < 0.5).all() and (t[t.group == "big"].mb >= 0.5).all()
    for g, w in (("small", 3), ("big", 1)):
        for k in range(2):
            listed = sorted(int(x) for f in range(w) for x in open(tmp_path / "out" / "batch" / g / f"t{k}" / f"ids_w{f}.txt").read().split())
            assert listed == sorted(t[(t.group == g) & (t.task == k)].body)
    s = t[t.group == "small"].groupby(["task", "worker"]).mb.sum()
    assert s.max() - s.min() <= t[t.group == "small"].mb.max() + 1e-9   # snake deal: lists differ by at most one mesh


def test_skip_done_and_merge(tmp_path, monkeypatch):
    cfg = _batch_cfg(tmp_path, dict(all={"mb": [0, None], "tasks": 1, "workers": 1}))
    import pandas as pd
    pd.DataFrame(dict(body=[], x=[], y=[], z=[], radius_um=[])).to_csv(cfg["soma_csv"], index=False)
    for b in (1, 2, 3, 4):
        (tmp_path / "mesh" / f"{b}.obj").write_text("v 0 0 0\n")
    (tmp_path / "swc" / "9.swc").write_text("")
    calls = []

    def fake(body, cfg, soma, no_soma_seed=False):
        calls.append(body)
        if body == 3 and len(calls) <= 3:
            raise RuntimeError("boom")
        open(f"{cfg['out_dir']}/{body}.nsk", "w").close()
        return dict(body=body, status="ok")

    monkeypatch.setattr(nsk, "generate", fake)
    monkeypatch.setattr(nsk, "neuromesh_commit", lambda: "x")
    nsk.run(cfg, [1, 2, 3], "b1_w0", skip_done=True)
    assert calls == [1, 2, 3] and nsk.done_bodies(cfg["out_dir"]) == {1, 2}
    (tmp_path / "out" / "2.nsk").unlink()                  # an ok row without its file is not done
    pd.DataFrame(dict(body=[4], status=["ok"])).to_csv(tmp_path / "out" / "stats_probe.csv", index=False)
    open(tmp_path / "out" / "4.nsk", "w").close()
    nsk.run(cfg, [1, 2, 3], "b2_w0", skip_done=True)
    assert calls[3:] == [2, 3]
    t = nsk.merge_stats(cfg)
    assert list(t.body) == [1, 2, 3] and (t.status == "ok").all()       # body 3: the ok row of the rerun wins; probe tag ignored
    assert t.set_index("body").tag[3] == "b2_w0"
    assert open(tmp_path / "out" / "missing.txt").read().split() == ["4"]
    assert open(tmp_path / "out" / "no_mesh.txt").read().split() == ["9"]
