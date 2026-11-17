"""NSK skeletons from the cleaned hemibrain meshes, with loop statistics.

  python -m neuromend.nsk run --config configs/nsk.yaml --ids 123 456 [--two-seed 123] [--tag probe]     (inside Slurm, GPU)
  python -m neuromend.nsk plan  --config configs/nsk.yaml       id lists of the batch (slurm/nsk_batch.sbatch runs them)
  python -m neuromend.nsk run   --config configs/nsk.yaml --ids-file <list> --skip-done --tag <unique>
  python -m neuromend.nsk merge --config configs/nsk.yaml       out_dir/stats.csv, missing.txt, no_mesh.txt

Per neuron (neuromesh, no new skeletonizer):
  mesh (µm) -> mesh_sdf -> build_skeleton (raw) -> clean_skeleton (cln) -> simplify_skeleton
  -> out_dir/<body>.nsk (neuroarch `to_nsk`), coordinates and radius in µm.
The seed is the annotated soma centre; without one, the vertex farthest from the centroid of the largest
mesh piece (by vertex count), the rule `_pick_seeds` applies to the other pieces.

The record of a neuron is taken from the NSK file as written:
  nodes, edges, components, loops, tips, branch_nodes, cable_um, median_edge_um   the whole NSK
  loop_edges, loop_cable_um    edges on a cycle (non-bridge edges) of the NSK without its soma region,
                               the graph the tokenizer sees
  loop_cable_frac              loop_cable_um / cable_um (cable of the whole NSK)

Tokens of an NSK (`prepare_nsk`): the soma region is dropped, every component is cut to a spanning tree
(`spanning_forest`: all bridges stay, each cycle loses its shortest edges; a cut edge carries no token), then
re-rooting, resampling and tokens as for an SWC (skelmae). A token is `on_loop` when it holds cable of a loop edge.
  n_tokens, on_loop_tokens, collinear_pct
  crop_loop_frac_<N>, crop_loop_frac_nolimit   share of random crop centres (skelmae's sampling: `n_centers`
                               resampled nodes drawn from default_rng([seed, body]), ball of `crop_radius_um`)
                               whose crop holds an `on_loop` token, with at most N tokens and with no limit
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import time
import traceback
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

from .skeleton_fragments import SkeletonFragments, fragments_from_parent, load_fragments
from .skelmae import EPS, Prepared, collinear, reroot_at_tips, resample, root_dist, tokenize


@dataclass
class NskGraph:
    xyz: np.ndarray     # (N, 3) float64, µm
    radius: np.ndarray  # (N,)   float64, µm
    edges: np.ndarray   # (K, 2) int64 node indices, undirected; cycles allowed

    def edge_len(self) -> np.ndarray:
        return np.linalg.norm(self.xyz[self.edges[:, 0]] - self.xyz[self.edges[:, 1]], axis=1)


# ---------------------------------------------------------------- NSK file

def write_nsk(skel: dict, path: str, soma_location=None) -> None:
    """Write a neuromesh skeleton dict (`nodes`, `radius`, `edges`) as NSK. Sample ids are 1-based."""
    from neuroarch.geometry import NeuronSkeleton, to_nsk
    from neuromesh.mesh_skeleton import skeleton_to_nsk

    d = skeleton_to_nsk(dict(nodes=np.asarray(skel["nodes"], float).reshape(-1, 3), radius=np.asarray(skel["radius"], float),
                             edges=np.asarray(skel["edges"], np.int64).reshape(-1, 2)))
    vertices = pd.DataFrame(dict(x=d["x"], y=d["y"], z=d["z"], radius=d["r"], identifier=d["identifier"]), index=d["sample"])
    segments = pd.DataFrame(dict(start=d["segment_start"], end=d["segment_end"]), dtype=np.int64)
    # root: without a soma location NeuronSkeleton takes the widest vertex; it is not written to the file
    to_nsk(NeuronSkeleton({"vertices": vertices, "segments": segments}, format="nsk", soma_location=soma_location), path)


def load_nsk_graph(path: str) -> NskGraph:
    """Read an NSK file as a graph in µm. NSK is already in µm: no `voxel_um` here."""
    from neuroarch.geometry import load_nsk

    v, s = load_nsk(path)
    ids = v.index.to_numpy()
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate sample ids")
    order = np.argsort(ids)
    e = s[["start", "end"]].to_numpy(np.int64).reshape(-1, 2)
    pos = np.searchsorted(ids[order], e)
    if e.size and ((pos >= len(ids)).any() or not np.array_equal(ids[order][np.minimum(pos, len(ids) - 1)], e)):
        raise ValueError(f"{path}: segment references a missing sample id")
    return NskGraph(v[["x", "y", "z"]].to_numpy(np.float64), v["radius"].to_numpy(np.float64), order[pos].astype(np.int64))


# ---------------------------------------------------------------- loops

def loop_edge_mask(n: int, edges: np.ndarray) -> np.ndarray:
    """(K,) bool: the edge lies on a cycle, i.e. it is not a bridge.

    A self-loop and both copies of a duplicate edge count as on a cycle, so the mask is empty exactly when
    `skeleton_stats(...)["loops"]` (K - N + components) is 0. Iterative DFS low-link, no recursion.
    """
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    K = len(edges)
    a = coo_matrix((np.r_[np.arange(K), np.arange(K)] + 1, (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                   shape=(n, n))
    # CSR by hand: coo -> csr would sum the ids of duplicate edges
    order = np.argsort(a.row, kind="stable")
    nbr, eid = a.col[order], a.data[order] - 1
    indptr = np.r_[0, np.cumsum(np.bincount(a.row, minlength=n))]

    disc = np.full(n, -1, np.int64)
    low = np.zeros(n, np.int64)
    nxt = indptr[:-1].copy()            # next adjacency slot to look at, per node
    t = 0
    for root in range(n):
        if disc[root] >= 0:
            continue
        disc[root] = low[root] = t; t += 1
        stack = [(root, -1)]            # (node, edge it was entered by)
        while stack:
            u, pe = stack[-1]
            if nxt[u] < indptr[u + 1]:
                v, e = int(nbr[nxt[u]]), int(eid[nxt[u]])
                nxt[u] += 1
                if e == pe or v == u:
                    continue
                if disc[v] < 0:
                    disc[v] = low[v] = t; t += 1
                    stack.append((v, e))
                else:
                    low[u] = min(low[u], disc[v])
            else:
                stack.pop()
                if stack:
                    low[stack[-1][0]] = min(low[stack[-1][0]], low[u])
    # (u, v) is a bridge iff it is a DFS tree edge with low[child] > disc[parent]. A non-tree edge, or the second
    # copy of a tree edge, is a back edge from `child` and has pulled low[child] down to disc[parent] or below.
    u, v = edges[:, 0], edges[:, 1]
    deeper = disc[u] > disc[v]
    child, parent = np.where(deeper, u, v), np.where(deeper, v, u)
    return (low[child] <= disc[parent]) | (u == v)


def remove_soma_graph(g: NskGraph, soma: tuple[np.ndarray, float] | None, soma_exclude_radii: float) -> tuple[NskGraph, np.ndarray, np.ndarray]:
    """Drop the nodes within `soma_exclude_radii` soma radii of the soma centre (as `fracture.soma_region`) and their edges.

    Returns
      h: the remaining graph.
      orig: (N',) index of each kept node in `g`.
      boundary: (N',) bool, kept nodes that had a dropped neighbour.
    """
    keep = np.ones(len(g.xyz), bool) if soma is None else np.linalg.norm(g.xyz - soma[0], axis=1) > soma_exclude_radii * soma[1]
    new = np.cumsum(keep) - 1
    ke = keep[g.edges].reshape(-1, 2)
    hit = np.zeros(len(keep), bool)
    hit[g.edges[ke[:, 0] & ~ke[:, 1], 0]] = True
    hit[g.edges[ke[:, 1] & ~ke[:, 0], 1]] = True
    return NskGraph(g.xyz[keep], g.radius[keep], new[g.edges[ke.all(1)]].reshape(-1, 2)), np.flatnonzero(keep), hit[keep]


def graph_record(g: NskGraph, soma: tuple[np.ndarray, float] | None, soma_exclude_radii: float) -> dict:
    """The NSK columns of the per-neuron record (module docstring)."""
    from neuromesh.mesh_skeleton import skeleton_stats

    L = g.edge_len()
    cable = float(L.sum())
    h = remove_soma_graph(g, soma, soma_exclude_radii)[0]
    m = loop_edge_mask(len(h.xyz), h.edges)
    loop_cable = float(h.edge_len()[m].sum())
    return dict(**skeleton_stats(dict(nodes=g.xyz, edges=g.edges)), cable_um=cable,
                median_edge_um=float(np.median(L)) if len(L) else np.nan,
                loop_edges=int(m.sum()), loop_cable_um=loop_cable, loop_cable_frac=loop_cable / cable if cable > 0 else np.nan)


# ---------------------------------------------------------------- tokens of an NSK

def _pair_key(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)      # scipy returns int32 indices: min * n would wrap above ~46,000 nodes
    return np.minimum(a, b) * n + np.maximum(a, b)


def spanning_forest(g: NskGraph, loop: np.ndarray) -> tuple[SkeletonFragments, np.ndarray]:
    """Cut every component of `g` to a spanning tree. `loop` = `loop_edge_mask` of `g`.

    The tree keeps the most cable (maximum spanning tree on edge length), so every bridge stays and a cycle loses
    its shortest edge. A self-loop and the extra copies of a duplicate edge are cut.
    Returns the forest (parents from a breadth-first walk; `reroot_at_tips` re-roots it) and `kept` (K,) bool.
    """
    n, K = len(g.xyz), len(g.edges)
    a, b, L = g.edges[:, 0], g.edges[:, 1], g.edge_len()
    key = _pair_key(a, b, n)
    first = np.zeros(K, bool)
    first[np.unique(key, return_index=True)[1]] = True
    cand = np.flatnonzero(first & (a != b) & loop)               # a tree edge is chosen among these
    kept = first & ~loop                                         # bridges
    if len(cand):
        # bridges get the smallest weight, so they are all in the tree; weights are > 0 (0 = no edge for scipy)
        use = np.r_[np.flatnonzero(kept), cand]
        w = np.r_[np.full(int(kept.sum()), 0.5), 1.0 + (L[cand].max() - L[cand])]
        t = minimum_spanning_tree(coo_matrix((w, (a[use], b[use])), shape=(n, n))).tocoo()
        kept = kept | (first & np.isin(key, _pair_key(t.row, t.col, n)))
    # one breadth-first walk from an extra node tied to one node of every component
    ta, tb = a[kept], b[kept]
    _, lab = connected_components(coo_matrix((np.ones(len(ta)), (ta, tb)), shape=(n, n)), directed=False)
    rep = np.unique(lab, return_index=True)[1]
    tree = coo_matrix((np.ones(len(ta) + len(rep)), (np.r_[ta, np.full(len(rep), n)], np.r_[tb, rep])), shape=(n + 1, n + 1))
    parent = breadth_first_order(tree.tocsr(), n, directed=False)[1][:n].astype(np.int64)
    parent[parent == n] = -1
    if not n:
        return SkeletonFragments(g.xyz, g.radius, parent, np.zeros(0, np.int64), np.zeros(0, np.int64)), kept
    return fragments_from_parent(g.xyz, g.radius, parent), kept


def prepare_nsk(g: NskGraph, cfg: dict, soma: tuple[np.ndarray, float] | None = None) -> Prepared:
    """Tokens of one NSK graph, with `on_loop` (module docstring). `cfg`: `soma_exclude_radii`, `step_um`, `nodes_per_token`, `radius_floor_um`."""
    h, _, boundary = remove_soma_graph(g, soma, cfg["soma_exclude_radii"])
    loop = loop_edge_mask(len(h.xyz), h.edges)
    f, kept = spanning_forest(h, loop)
    f, _ = reroot_at_tips(f)
    # is the tree edge (node, parent) a loop edge? asked after re-rooting, which turns parent links around
    n, child = len(f.xyz), np.flatnonzero(f.parent >= 0)
    on = np.zeros(n, bool)
    on[child] = np.isin(_pair_key(child, f.parent[child], n), _pair_key(h.edges[loop, 0], h.edges[loop, 1], n))
    r, src_edge, s, near = resample(f, cfg["step_um"])
    # loop cable from the root to each resampled node; its increase over an interval is the loop cable on that interval
    s0, lc0 = root_dist(f), root_dist(f, np.where(on, np.linalg.norm(f.xyz - f.xyz[np.maximum(f.parent, 0)], axis=1), 0.0))
    e = np.maximum(src_edge, 0)                                  # the node lies on the tree edge (e, parent[e])
    up = np.maximum(f.parent[e], 0)
    lc = np.where(src_edge >= 0, lc0[up] + np.where(on[e], s - s0[up], 0.0), 0.0)
    flag_loop = (r.parent >= 0) & (lc - lc[np.maximum(r.parent, 0)] > EPS)
    flag_soma = np.zeros(len(r.xyz), bool)
    flag_soma[near[boundary]] = True
    tok = tokenize(r, cfg["nodes_per_token"], cfg["radius_floor_um"], s, flag_soma, flag_loop)
    col = collinear(tok, src_edge, s, f)
    T = len(tok.k)
    stats = dict(n_tokens=T, on_loop_tokens=int(tok.on_loop.sum()), collinear_pct=100 * col.sum() / T if T else np.nan,
                 soma_nodes=len(g.xyz) - len(h.xyz), cut_edges=int((~kept).sum()))
    return Prepared(tok, r, src_edge, s, col, stats)


def crop_has_loop(p: Prepared, x0: np.ndarray, radius_um: float, max_tokens: int | None) -> np.ndarray:
    """(C,) bool: the crop around each centre `x0` (C, 3) holds an `on_loop` token, as `skelmae.crop(...).on_loop.any()`."""
    tok, out = p.tok, np.zeros(len(x0), bool)
    if not tok.on_loop.any() or not len(x0):
        return out
    if max_tokens is None or max_tokens >= len(tok.k):
        return cKDTree(tok.center[tok.on_loop]).query(x0)[0] <= radius_um
    d, i = cKDTree(tok.center).query(x0, k=max_tokens)           # the max_tokens nearest tokens of each centre
    d, i = d.reshape(len(x0), -1), i.reshape(len(x0), -1)
    return (tok.on_loop[i] & (d <= radius_um)).any(1)


def token_record(g: NskGraph, body: int, cfg: dict, soma: tuple[np.ndarray, float] | None) -> dict:
    """The token columns of the per-neuron record (module docstring)."""
    p = prepare_nsk(g, cfg, soma)
    row = {k: p.stats[k] for k in ("n_tokens", "on_loop_tokens", "collinear_pct")}
    rng = np.random.default_rng([cfg["seed"], body])
    x0 = p.frags.xyz[rng.integers(len(p.frags.xyz), size=cfg["n_centers"])] if len(p.tok.k) else np.zeros((0, 3))
    for N in cfg["crop_loop_max_tokens"]:
        hit = crop_has_loop(p, x0, cfg["crop_radius_um"], N)
        row[f"crop_loop_frac_{'nolimit' if N is None else N}"] = float(hit.mean()) if len(x0) else np.nan
    return row


# ---------------------------------------------------------------- mesh pieces and seed

def mesh_pieces(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(labels (N,), vertex count per piece), on the mesh edges `build_skeleton` uses (`_pick_seeds`)."""
    from neuromesh.mesh_skeleton import _mesh_edges

    E, _ = _mesh_edges(V, np.asarray(F).reshape(-1, 3))
    n = len(V)
    _, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    return lab, np.bincount(lab)


def pick_seed(V: np.ndarray, lab: np.ndarray, size: np.ndarray, soma: tuple[np.ndarray, float] | None,
              min_component_verts: int, seed_point: np.ndarray | None = None) -> tuple[np.ndarray, str, int]:
    """(seed point (3,), seed_kind, number of pieces `build_skeleton` skips).

    given: `seed_point`, when passed. soma: the annotated soma centre. Otherwise `farthest_from_centroid`: on the largest piece (vertex count),
    the vertex farthest from the piece's centroid. `_pick_seeds` seeds the piece nearest the seed point whatever
    its size and skips every other piece under `min_component_verts`.
    """
    V = np.asarray(V, np.float64)
    if seed_point is not None:
        seed, kind = np.asarray(seed_point, float), "given"
    elif soma is not None:
        seed, kind = np.asarray(soma[0], float), "soma"
    else:
        idx = np.flatnonzero(lab == np.argmax(size))
        seed, kind = V[idx[np.argmax(np.linalg.norm(V[idx] - V[idx].mean(0), axis=1))]], "farthest_from_centroid"
    main = lab[np.argmin(np.linalg.norm(V - seed, axis=1))]
    small = size < min_component_verts
    return seed, kind, int(small.sum() - small[main])


# ---------------------------------------------------------------- one neuron

def skeletonize(V: np.ndarray, F: np.ndarray, seed: np.ndarray, cfg: dict, sec: dict | None = None) -> tuple[dict, dict, dict]:
    """(raw, cln, skel) skeleton dicts of one mesh. Needs warp: run inside Slurm. `sec` receives the seconds per stage."""
    from neuromesh.mesh_sdf import mesh_sdf, vertex_normals
    from neuromesh.mesh_skeleton import build_skeleton, clean_skeleton, simplify_skeleton

    t = [time.perf_counter()]
    N = vertex_normals(V, F)
    sdf = mesh_sdf(V, F, normals=N, **cfg["sdf"])
    t.append(time.perf_counter())
    raw = build_skeleton(V, F, sdf, seed, normals=N, **cfg["build"])
    t.append(time.perf_counter())
    cln = clean_skeleton(raw, **cfg["clean"])
    t.append(time.perf_counter())
    skel = simplify_skeleton(cln, **cfg["simplify"])
    t.append(time.perf_counter())
    if sec is not None:
        sec.update({f"sec_{k}": b - a for k, a, b in zip(("sdf", "build", "clean", "simplify"), t[:-1], t[1:])})
    return raw, cln, skel


def _gpu_mem_high_gb() -> float:
    """High-water mark of warp's CUDA memory pool in this process, GB; nan without a GPU."""
    try:
        import warp as wp
        return wp.get_mempool_used_mem_high("cuda:0") / 1e9
    except Exception:
        return float("nan")


def swc_bbox_diff(g: NskGraph, cfg: dict, body: int) -> float:
    """Unit check: the largest difference (µm) between a side of the NSK bounding box and of the official SWC's (voxels * voxel_um); nan without an SWC."""
    path = os.path.join(cfg["swc_dir"], f"{body}.swc")
    if not os.path.exists(path) or not len(g.xyz):
        return float("nan")
    xyz = load_fragments(path, cfg["voxel_um"]).xyz
    return float(max(np.abs(g.xyz.min(0) - xyz.min(0)).max(), np.abs(g.xyz.max(0) - xyz.max(0)).max()))


def generate(body: int, cfg: dict, soma: tuple[np.ndarray, float] | None, no_soma_seed: bool = False) -> dict:
    """Mesh -> out_dir/<body>.nsk; returns the neuron's record.

    `no_soma_seed`: seed by the rule for neurons without a soma although `soma` is given (two-seed comparison);
    the file is then out_dir/<body>_farthest.nsk. The soma is still removed for the loop edges and the tokens.
    """
    from neuromesh.mesh_sdf import load_mesh
    from neuromesh.mesh_skeleton import skeleton_stats

    sec, t = {}, [time.perf_counter()]
    V, F = load_mesh(os.path.join(cfg["mesh_dir"], f"{body}.obj"))
    t.append(time.perf_counter())
    lab, size = mesh_pieces(V, F)
    seed, kind, skipped = pick_seed(V, lab, size, None if no_soma_seed else soma, cfg["build"]["min_component_verts"])
    t.append(time.perf_counter())
    raw, cln, skel = skeletonize(V, F, seed, cfg, sec=sec)
    t.append(time.perf_counter())
    path = os.path.join(cfg["out_dir"], f"{body}_farthest.nsk" if no_soma_seed else f"{body}.nsk")
    write_nsk(skel, path)
    g = load_nsk_graph(path)
    lo, hi = V.min(0), V.max(0)
    rec = graph_record(g, soma, cfg["soma_exclude_radii"])
    t.append(time.perf_counter())
    tok = token_record(g, body, cfg, soma)
    t.append(time.perf_counter())
    loops_clean = skeleton_stats(cln)["loops"]
    box = {f"{w}_{k}{a}": float(v) for w, k, b in (("mesh", "min_", lo), ("mesh", "max_", hi), ("nsk", "min_", g.xyz.min(0)), ("nsk", "max_", g.xyz.max(0)))
           for a, v in zip("xyz", b)} if len(g.xyz) else {}
    return dict(body=body, **rec, loops_raw=skeleton_stats(raw)["loops"], loops_clean=loops_clean,
                loops_changed_by_simplify=rec["loops"] != loops_clean, **tok,
                mesh_vertices=len(V), mesh_faces=len(F), mesh_pieces=len(size), mesh_pieces_skipped=skipped, seed_kind=kind,
                has_soma=soma is not None, **box, swc_bbox_diff_um=swc_bbox_diff(g, cfg, body),
                sec_load=t[1] - t[0], sec_pieces=t[2] - t[1], **sec, sec_nsk=t[4] - t[3], sec_tokens=t[5] - t[4],
                peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, gpu_mem_high_gb=_gpu_mem_high_gb(),
                seconds=time.perf_counter() - t[0], status="ok")


# ---------------------------------------------------------------- CLI

def load_config(path: str) -> dict:
    """configs/nsk.yaml, plus the soma source of the fracture generator's config and the token and crop settings of skelmae's."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["fracture_config"]) as f:
        frac = yaml.safe_load(f)
    with open(cfg["skelmae_config"]) as f:
        mae = yaml.safe_load(f)
    return (cfg | {k: frac[k] for k in ("soma_csv", "soma_exclude_radii")}
            | {k: mae[k] for k in ("step_um", "nodes_per_token", "radius_floor_um", "crop_radius_um", "seed", "n_centers", "swc_dir", "voxel_um")})


def _git_commit(d: str) -> str:
    """Short commit of the checkout holding directory `d`, with `+dirty` when tracked files under `d` are modified."""
    git = lambda *a: subprocess.run(["git", "-C", d, *a], capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain", "--untracked-files=no", "--", d) else "")


def neuromesh_commit() -> str:
    """Commit of the neuromesh checkout that is imported, with `+dirty` when its package files are modified."""
    import neuromesh.mesh_skeleton as m

    return _git_commit(os.path.dirname(m.__file__))


def repo_commit() -> str:
    """Commit of this repository (the directory above src/), with `+dirty` when tracked files are modified."""
    return _git_commit(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def done_bodies(out_dir: str) -> set[int]:
    """Bodies with a row of status ok in some out_dir/stats_<tag>.csv whose out_dir/<body>.nsk exists."""
    done = set()
    for f in sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []:
        if f.startswith("stats_") and f.endswith(".csv"):
            t = pd.read_csv(os.path.join(out_dir, f), usecols=["body", "status"])
            done |= {int(b) for b in t.body[t.status == "ok"] if os.path.exists(os.path.join(out_dir, f"{int(b)}.nsk"))}
    return done


def run(cfg: dict, ids: list[int], tag: str, two_seed: list[int] = (), skip_done: bool = False) -> pd.DataFrame:
    """One record per body, written after every neuron. `two_seed`: these bodies are also run with the no-soma seed rule.

    `skip_done`: bodies `done_bodies` finds are not redone (a failed body is). out_dir/stats_<tag>.csv is
    overwritten, so a rerun needs a new `tag`.

    `peak_rss_gb` and `gpu_mem_high_gb` are high-water marks of the process: they belong to the largest neuron so far.
    """
    os.makedirs(cfg["out_dir"], exist_ok=True)
    n_given, skipped = len(ids), []
    if skip_done:
        done = done_bodies(cfg["out_dir"])
        skipped = [b for b in ids if b in done]
        ids = [b for b in ids if b not in done]
    print(f"{tag}: {n_given} bodies given, {len(skipped)} already done, {len(ids)} to run", flush=True)
    with open(os.path.join(cfg["out_dir"], f"run_{tag}.json"), "w") as f:
        json.dump(dict(neuromesh_commit=neuromesh_commit(), repo_commit=repo_commit(), host=os.uname().nodename,
                       slurm_job=os.environ.get("SLURM_JOB_ID"), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                       config=cfg, bodies=ids, skipped_done=skipped, two_seed=list(two_seed)), f, indent=1)
    somas = {}
    rows = []
    for body, alt in [(b, False) for b in ids] + [(b, True) for b in two_seed if somas.get(b) is not None]:
        try:
            rows.append(generate(body, cfg, somas.get(body), no_soma_seed=alt))
        except Exception as e:  # keep the run alive; the error is the neuron's status
            traceback.print_exc()
            rows.append(dict(body=body, status=repr(e)))
        pd.DataFrame(rows).to_csv(os.path.join(cfg["out_dir"], f"stats_{tag}.csv"), index=False)
        print(pd.Series(rows[-1]).to_string(), "\n", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- batch

def mesh_sizes(mesh_dir: str) -> pd.Series:
    """body -> OBJ file size in bytes, for every <body>.obj of mesh_dir."""
    out = {}
    with os.scandir(mesh_dir) as it:
        for e in it:
            if e.name.endswith(".obj") and e.name[:-4].isdigit():
                out[int(e.name[:-4])] = e.stat().st_size
    return pd.Series(out, dtype=np.int64).sort_index()


def plan_batch(cfg: dict) -> pd.DataFrame:
    """Id lists of the batch: batch.dir/<group>/t<k>/ids_w<j>.txt, one list per worker of each Slurm array task.

    A group is an OBJ size window [lo, hi) in MB (1e6 bytes; hi null = no bound). Its bodies, sorted by size,
    are dealt snake-wise over the tasks * workers lists (each list gets about the same MB), then each list is
    shuffled (default_rng([seed, group index, list index])) so that the largest meshes of a task do not run at once.
    Returns one row per body: body, mb, group, task, worker.
    """
    b = cfg["batch"]
    size = mesh_sizes(cfg["mesh_dir"]) / 1e6
    rows = []
    for gi, (name, g) in enumerate(b["groups"].items()):
        lo, hi = g["mb"]
        sel = size[(size >= lo) & (size < (np.inf if hi is None else hi))].sort_values(ascending=False)
        n = g["tasks"] * g["workers"]
        lists = [[] for _ in range(n)]
        for i, body in enumerate(sel.index):
            r, k = divmod(i, n)
            lists[k if r % 2 == 0 else n - 1 - k].append(int(body))
        for k, ids in enumerate(lists):
            ids = list(np.random.default_rng([b["seed"], gi, k]).permutation(ids)) if ids else []
            t, w = divmod(k, g["workers"])
            d = os.path.join(b["dir"], name, f"t{t}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"ids_w{w}.txt"), "w") as f:
                f.write("".join(f"{x}\n" for x in ids))
            rows += [dict(body=x, mb=float(size[x]), group=name, task=t, worker=w) for x in ids]
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(b["dir"], "plan.csv"), index=False)
    if len(t):
        print(t.groupby(["group", "task", "worker"]).mb.agg(["count", "sum", "max"]).round(1).to_string())
    return t


def merge_stats(cfg: dict) -> pd.DataFrame:
    """out_dir/stats.csv: one row per body over every out_dir/stats_<tag>.csv, its row of status ok when there is one.

    Also writes out_dir/missing.txt (meshes in mesh_dir with no row) and out_dir/no_mesh.txt (official SWC without a mesh).
    """
    out = cfg["out_dir"]
    parts = [pd.read_csv(os.path.join(out, f)).assign(tag=f[6:-4]) for f in sorted(os.listdir(out)) if f.startswith("stats_") and f.endswith(".csv")]
    t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["body", "status", "tag"])
    t = t[t.tag.str.startswith(cfg["batch"]["tag_prefix"])]
    t = (t.assign(_bad=t.status != "ok").sort_values(["_bad", "tag"], kind="stable")
          .drop_duplicates("body").drop(columns="_bad").sort_values("body"))
    t.to_csv(os.path.join(out, "stats.csv"), index=False)
    meshes = set(mesh_sizes(cfg["mesh_dir"]).index)
    swc = {int(f[:-4]) for f in os.listdir(cfg["swc_dir"]) if f.endswith(".swc") and f[:-4].isdigit()}
    missing = sorted(meshes - set(t.body.astype(int)))
    no_mesh = sorted(swc - meshes)
    for name, ids in (("missing.txt", missing), ("no_mesh.txt", no_mesh)):
        with open(os.path.join(out, name), "w") as f:
            f.write("".join(f"{x}\n" for x in ids))
    print(f"{len(t)} bodies with a row ({(t.status == 'ok').sum()} ok, {(t.status != 'ok').sum()} failed); "
          f"{len(missing)} meshes without a row; {len(no_mesh)} SWC without a mesh")
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "plan", "merge"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--ids", nargs="+", type=int, default=[])
    ap.add_argument("--ids-file", help="file with one body per line, added to --ids")
    ap.add_argument("--two-seed", nargs="*", type=int, default=[], help="bodies with a soma that are also run with the no-soma seed rule")
    ap.add_argument("--tag", default="probe", help="the record goes to out_dir/stats_<tag>.csv")
    ap.add_argument("--skip-done", action="store_true", help="do not redo bodies with an ok row and an NSK in out_dir")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.cmd == "plan":
        plan_batch(cfg)
    elif a.cmd == "merge":
        merge_stats(cfg)
    else:
        ids = list(a.ids)
        if a.ids_file:
            with open(a.ids_file) as f:
                ids += [int(x) for x in f.read().split()]
        run(cfg, ids, a.tag, a.two_seed, skip_done=a.skip_done)


if __name__ == "__main__":
    main()
