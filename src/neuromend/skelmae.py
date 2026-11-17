"""Skeleton-only MAE data: soma removal, re-rooting, resampling, tokens, crop.

  python -m neuromend.skelmae probe --config configs/skelmae.yaml --ids 123 456   # 1-3 neurons, inside Slurm

One neuron goes through (`prepare`), all lengths in µm:
  0. remove_soma     drop the nodes of the soma region; kept nodes that had a dropped neighbour are flagged.
  1. reroot_at_tips  root every component at a tip, so that every path has one direction.
  2. resample        per unbranched path (tip or branch point to the next), both end nodes are kept and
                     n = max(1, ceil(len / step_um)) equal intervals are placed between them.
  3. tokenize        each path, oriented parent -> child, is cut into windows of `nodes_per_token`
                     consecutive nodes. A branch node is the last node of its parent path and the first
                     node of each child path. A short last window is padded and masked.
  4. crop            the tokens whose center lies in a Euclidean ball, kept whole; of these at most the
                     `max_tokens` nearest to the ball's center.

Arc lengths (`s`, the collinear count) are measured along the skeleton before resampling: the resampled
polyline cuts corners and is slightly shorter.
"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml

from .fracture import soma_region
from .skeleton_fragments import SkeletonFragments, fragments_from_parent, load_fragments

EPS = 1e-9  # two arc lengths (µm), or two interval counts, closer than this are equal


@dataclass
class Tokens:
    """The T tokens of one neuron, K = nodes per token."""
    feat: np.ndarray           # (T, K, 4) node xyz minus token center, µm; log r (r in µm, floored). 0 on padded nodes
    center: np.ndarray         # (T, 3) mean of the valid nodes, µm
    valid: np.ndarray          # (T, K) bool, False on padded nodes
    path: np.ndarray           # (T,) path id
    k: np.ndarray              # (T,) index of the token along its path
    prev: np.ndarray           # (T,) predecessor token: the previous token on the path, or the parent path's last token; -1 on the first token of a root path
    s: np.ndarray              # (T,) arc length from the component's root along the tree, mean over the valid nodes, µm
    comp: np.ndarray           # (T,) component label in the tokenized skeleton
    soma_boundary: np.ndarray  # (T,) bool, the token holds a node flagged by `remove_soma`
    on_loop: np.ndarray        # (T,) bool, the token holds cable of a loop edge (NSK only, see `tokenize`); all False for an SWC
    node: np.ndarray           # (T, K) index of each node in the tokenized skeleton, -1 on padded nodes


@dataclass
class CropTokens:
    """The M tokens of one crop. `valid`, `path`, `k`, `s`, `comp`, `soma_boundary`, `on_loop` are the whole neuron's values."""
    feat: np.ndarray           # (M, K, 4) node offsets / feat_scale_um; log r unchanged
    center: np.ndarray         # (M, 3) (center - x0) / radius_um
    valid: np.ndarray
    path: np.ndarray
    k: np.ndarray
    s: np.ndarray
    comp: np.ndarray
    soma_boundary: np.ndarray
    on_loop: np.ndarray
    idx: np.ndarray            # (M,) index of the token in the whole neuron's Tokens
    prev: np.ndarray           # (M,) predecessor, re-indexed to the crop; -1 when there is none or it lies outside the ball
    crop_boundary: np.ndarray  # (M,) bool, the predecessor or a successor is not in the crop
    radius_eff: float          # µm: radius_um, or the distance of the farthest kept token when the limit was reached
    n_inside: int              # tokens inside the ball before the limit; n_inside > M: the limit was reached


@dataclass
class Prepared:
    tok: Tokens
    frags: SkeletonFragments   # the resampled skeleton; `tok.node` indexes it
    src_edge: np.ndarray       # (N',) see `resample`
    s: np.ndarray              # (N',) see `resample`
    collinear: np.ndarray      # (T,) bool, see `collinear`
    stats: dict                # counts and seconds per stage


# ---------------------------------------------------------------- skeleton preparation

def remove_soma(f: SkeletonFragments, region: np.ndarray) -> tuple[SkeletonFragments, np.ndarray, np.ndarray]:
    """Drop the nodes where `region` (N,) is True.

    Returns
      g: the remaining skeleton, components and degrees recomputed.
      boundary: (N',) bool, kept nodes that had a neighbour in the region.
      orig: (N',) index of each kept node in `f`.
    """
    c, p = f.edges()
    keep = ~region
    hit = np.zeros(len(keep), bool)
    hit[c[keep[c] & region[p]]] = True
    hit[p[keep[p] & region[c]]] = True
    orig = np.flatnonzero(keep)
    new = np.cumsum(keep) - 1
    par = np.maximum(f.parent[orig], 0)
    par = np.where((f.parent[orig] >= 0) & keep[par], new[par], -1)
    return fragments_from_parent(f.xyz[orig], f.radius[orig], par), hit[orig], orig


def reroot_at_tips(f: SkeletonFragments) -> tuple[SkeletonFragments, int]:
    """Root every component at a tip: its root if that is a tip, else its tip with the lowest node index.

    Returns the skeleton with new parents (same nodes, components, degrees) and the number of components re-rooted.
    """
    root = np.flatnonzero(f.parent < 0)
    move = root[f.degree[root] >= 2]
    if not len(move):
        return f, 0
    tip = np.flatnonzero(f.degree == 1)
    comp, first = np.unique(f.comp[tip], return_index=True)  # tips are in index order: first = lowest
    low = np.full(f.n_comp, -1, np.int64)
    low[comp] = tip[first]
    parent = f.parent.copy()
    for cur in low[f.comp[move]].tolist():  # reverse the parent links from the new root up to the old one
        prev = -1
        while cur >= 0:
            nxt = int(parent[cur])
            parent[cur] = prev
            prev, cur = cur, nxt
    return SkeletonFragments(f.xyz, f.radius, parent, f.comp, f.degree), len(move)


def root_dist(f: SkeletonFragments, edge_w: np.ndarray | None = None) -> np.ndarray:
    """(N,) cable from each node up to the root of its component, µm.

    edge_w: (N,) weight of the edge from each node to its parent, summed instead of the edge length.
    """
    up = np.where(f.parent >= 0, f.parent, np.arange(len(f.parent)))
    # d = cable from each node to `up`
    d = np.linalg.norm(f.xyz - f.xyz[up], axis=1) if edge_w is None else np.where(f.parent >= 0, edge_w, 0.0)
    while True:
        nxt = up[up]
        if np.array_equal(nxt, up):
            return d
        d, up = d + d[up], nxt


@dataclass
class _Paths:
    """Unbranched paths of a skeleton rooted at tips, oriented parent -> child."""
    start: np.ndarray  # (P,) first node of each path: a root or a branch point
    node: np.ndarray   # (M,) the nodes after the start, path by path, in order; the last one is a tip or a branch point
    ptr: np.ndarray    # (P + 1,) path p = start[p], node[ptr[p]:ptr[p + 1]]
    cum: np.ndarray    # (M,) cable from the path's start to each node, µm


def _paths(f: SkeletonFragments) -> _Paths:
    n = len(f.parent)
    nonroot = f.parent >= 0
    if (f.degree[~nonroot] > 1).any():
        raise ValueError("a root has degree >= 2: call reroot_at_tips first")
    me = np.arange(n)
    par = np.where(nonroot, f.parent, me)
    el = np.linalg.norm(f.xyz - f.xyz[par], axis=1)
    inner = nonroot & (f.degree[par] == 2)  # the parent lies inside a path
    # jump = an ancestor on the same path, idx / arc = steps / cable up to it; doubled until it is the path's second node
    jump, idx, arc = np.where(inner, par, me), inner.astype(np.int64), np.where(inner, el, 0.0)
    while True:
        nxt = jump[jump]
        if np.array_equal(nxt, jump):
            break
        idx, arc, jump = idx + idx[jump], arc + arc[jump], nxt
    m = np.flatnonzero(nonroot)
    m = m[np.lexsort((idx[m], jump[m]))]
    head, cnt = np.unique(jump[m], return_counts=True)
    return _Paths(par[head], m, np.r_[0, np.cumsum(cnt)], arc[m] + el[jump[m]])


def resample(f: SkeletonFragments, step_um: float) -> tuple[SkeletonFragments, np.ndarray, np.ndarray, np.ndarray]:
    """Equally spaced nodes on every unbranched path of `f` (rooted at tips), spacing <= step_um along the path.

    Both end nodes of a path are kept; a branch node stays one node. xyz and radius are linear along arc
    length. A component of one node is kept as it is.

    Returns
      r: the resampled skeleton (N' nodes), rooted at the same tips.
      src_edge: (N',) the edge of `f` each new node lies on, as the index of the edge's child node; a node on
                an original node gets the edge that ends there; -1 for a root.
      s: (N',) cable from the component's root to each new node, measured along `f`.
      near: (N,) for each node of `f`, the new node nearest to it along its path (itself if it was kept).
    """
    P = _paths(f)
    nP, cnt = len(P.start), np.diff(P.ptr)
    end, L = P.node[P.ptr[1:] - 1], P.cum[P.ptr[1:] - 1]          # per path: last node, cable
    n_int = np.maximum(1, np.ceil(L / step_um - EPS)).astype(np.int64)
    root = np.flatnonzero(f.parent < 0)
    R = len(root)
    off = R + np.r_[0, np.cumsum(n_int)]                         # new nodes of path p: off[p] .. off[p + 1] - 1
    new = np.full(len(f.parent), -1, np.int64)                   # new index of the kept nodes
    new[root], new[end] = np.arange(R), off[1:] - 1

    # the original nodes of all paths, start included, laid one path after another on a line (`base`)
    mp = np.repeat(np.arange(nP), cnt)
    vptr = P.ptr + np.arange(nP + 1)
    v_node, v_cum = np.empty(vptr[-1], np.int64), np.zeros(vptr[-1])
    v_node[vptr[:-1]] = P.start
    v_node[np.arange(len(mp)) + mp + 1], v_cum[np.arange(len(mp)) + mp + 1] = P.node, P.cum
    base = np.cumsum(L + 1.0) - (L + 1.0)

    # new node j = 1..n_int of each path, at cable t from the path's start
    q = np.repeat(np.arange(nP), n_int)
    j = np.arange(len(q)) - (off[q] - R) + 1
    first, last = j == 1, j == n_int[q]
    t = L[q] * (j / n_int[q])
    i = np.searchsorted(v_cum + np.repeat(base, cnt + 1), t + base[q], side="left") - 1
    i = np.clip(i, vptr[q], vptr[q + 1] - 2)                     # t lies on the original edge (v_node[i], v_node[i + 1])
    a, b, seg = v_node[i], v_node[i + 1], v_cum[i + 1] - v_cum[i]
    w = np.clip(np.divide(t - v_cum[i], seg, out=np.ones_like(t), where=seg > 0), 0, 1)
    xyz = f.xyz[a] + w[:, None] * (f.xyz[b] - f.xyz[a])
    radius = f.radius[a] + w * (f.radius[b] - f.radius[a])
    xyz[last], radius[last] = f.xyz[end], f.radius[end]          # end nodes are kept as they are
    parent = np.arange(R - 1, R - 1 + len(q))
    parent[first] = new[P.start]
    all_xyz = np.concatenate([f.xyz[root], xyz])
    all_rad = np.r_[f.radius[root], radius]
    all_par = np.r_[np.full(R, -1), parent]
    r = (fragments_from_parent(all_xyz, all_rad, all_par) if len(all_par)
         else SkeletonFragments(all_xyz, all_rad, all_par.astype(np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)))

    s0 = root_dist(f)
    s = s0[P.start[q]] + t
    s[last] = s0[end]
    near = new.copy()
    jn = np.rint(np.divide(P.cum * n_int[mp], L[mp], out=np.zeros(len(mp)), where=L[mp] > 0)).astype(np.int64)
    dropped = new[P.node] < 0
    near[P.node[dropped]] = np.where(jn == 0, new[P.start[mp]], off[mp] + jn - 1)[dropped]
    return r, np.r_[np.full(R, -1), b], np.r_[s0[root], s], near


# ---------------------------------------------------------------- tokens and crop

def tokenize(f: SkeletonFragments, nodes_per_token: int, radius_floor_um: float,
             s: np.ndarray | None = None, soma_boundary: np.ndarray | None = None, on_loop: np.ndarray | None = None) -> Tokens:
    """Cut every unbranched path of `f` (rooted at tips) into windows of `nodes_per_token` consecutive nodes.

    No node is shared by two tokens of one path; the interval between two tokens belongs to neither. A branch
    node is in its parent path's last token and in each child path's first token.
    s: (N,) arc length of each node from its root; default: cable along `f` itself.
    soma_boundary: (N,) bool node flag; default: none.
    on_loop: (N,) bool, the interval from the node's parent to the node holds cable of a loop edge; default: none.
             A token is on a loop when one of its nodes has the flag. The start node of a path is not counted:
             the interval that ends there belongs to the parent path. Every interval then counts for one token.
    """
    K, P = nodes_per_token, _paths(f)
    nP, cnt = len(P.start), np.diff(P.ptr)
    nt = -(-(cnt + 1) // K)                                      # tokens per path
    toff = np.r_[0, np.cumsum(nt)]
    T = int(toff[-1])
    mp = np.repeat(np.arange(nP), cnt)
    pos = np.arange(len(mp)) - P.ptr[mp] + 1                     # position on the path; the start is 0
    node = np.full((T, K), -1, np.int64)
    node[toff[:-1], 0] = P.start
    node[toff[mp] + pos // K, pos % K] = P.node
    valid = node >= 0
    nd = np.where(valid, node, 0)
    w = valid / np.maximum(valid.sum(1, keepdims=True), 1)

    center = (f.xyz[nd] * w[..., None]).sum(1)
    feat = np.zeros((T, K, 4))
    feat[..., :3] = np.where(valid[..., None], f.xyz[nd] - center[:, None], 0.0)
    feat[..., 3] = np.where(valid, np.log(np.maximum(f.radius[nd], radius_floor_um)), 0.0)

    path = np.repeat(np.arange(nP), nt)
    k = np.arange(T) - toff[path]
    ends_at = np.full(len(f.parent), -1, np.int64)               # the path that ends at each node
    ends_at[P.node[P.ptr[1:] - 1]] = np.arange(nP)
    up = ends_at[P.start]                                        # parent path, -1 for a root path
    prev = np.arange(T) - 1
    prev[toff[:-1]] = np.where(up >= 0, toff[up + 1] - 1, -1)
    flag = np.zeros(len(f.parent), bool) if soma_boundary is None else soma_boundary
    loop = (np.zeros(len(f.parent), bool) if on_loop is None else on_loop)[nd] & valid
    loop[toff[:-1], 0] = False
    return Tokens(feat, center, valid, path, k, prev, ((root_dist(f) if s is None else s)[nd] * w).sum(1),
                  f.comp[node[:, 0]], (flag[nd] & valid).any(1), loop.any(1), node)


def collinear(tok: Tokens, src_edge: np.ndarray, s: np.ndarray, f: SkeletonFragments) -> np.ndarray:
    """(T,) bool: tokens without padding whose nodes all lie on one edge of `f`, the skeleton before resampling.

    `src_edge`, `s` come from `resample(f, ...)`. The token's arc-length span must lie within the edge, both
    edge ends included, so a token that starts on an original node counts.
    """
    out = tok.valid.all(1)
    e = src_edge[tok.node[out, -1]]                              # the edge that holds the last node
    out[out] = (e >= 0) & (s[tok.node[out, 0]] >= root_dist(f)[f.parent[np.maximum(e, 0)]] - EPS)
    return out


def crop(tok: Tokens, x0: np.ndarray, radius_um: float, feat_scale_um: float, max_tokens: int | None = None) -> CropTokens:
    """The tokens whose center lies within `radius_um` (Euclidean) of `x0`, kept whole.

    max_tokens: of these, keep at most this many, the nearest to `x0` (ties: the lower token index); None = no limit.
    The crop is then a smaller ball; centers are still divided by `radius_um`.
    """
    d = np.linalg.norm(tok.center - x0, axis=1)
    idx = np.flatnonzero(d <= radius_um)
    n_inside, radius_eff = len(idx), float(radius_um)
    if max_tokens is not None and n_inside > max_tokens:
        idx = np.sort(idx[np.lexsort((idx, d[idx]))[:max_tokens]])
        radius_eff = float(d[idx].max(initial=0.0))
    inside = np.zeros(len(d), bool)
    inside[idx] = True
    new = np.full(len(inside), -1, np.int64)
    new[idx] = np.arange(len(idx))
    has = tok.prev >= 0
    cut = np.zeros(len(inside), bool)
    cut[has] = ~inside[tok.prev[has]]                            # the predecessor lies outside
    cut[tok.prev[has & ~inside]] = True                          # a successor lies outside
    feat = tok.feat[idx].copy()
    feat[..., :3] /= feat_scale_um
    return CropTokens(feat, (tok.center[idx] - x0) / radius_um, tok.valid[idx], tok.path[idx], tok.k[idx], tok.s[idx],
                      tok.comp[idx], tok.soma_boundary[idx], tok.on_loop[idx], idx, np.where(has[idx], new[tok.prev[idx]], -1), cut[idx],
                      radius_eff, n_inside)


def prepare(f: SkeletonFragments, cfg: dict, soma: tuple[np.ndarray, float] | None = None) -> Prepared:
    """Steps 0-3 for one neuron. `cfg`: see `load_config`; `soma` = (centre µm, radius µm) or None."""
    t = [time.perf_counter()]
    g, boundary, _ = remove_soma(f, soma_region(f, cfg, soma))
    t.append(time.perf_counter())
    g, n_rerooted = reroot_at_tips(g)
    t.append(time.perf_counter())
    r, src_edge, s, near = resample(g, cfg["step_um"])
    t.append(time.perf_counter())
    flag = np.zeros(len(r.xyz), bool)
    flag[near[boundary]] = True
    tok = tokenize(r, cfg["nodes_per_token"], cfg["radius_floor_um"], s, flag)
    col = collinear(tok, src_edge, s, g)
    t.append(time.perf_counter())

    n_valid, T = tok.valid.sum(1), max(len(tok.k), 1)
    cable, cable_g, spacing = f.edge_len().sum(), g.edge_len().sum(), r.edge_len()
    stats = dict(
        n_nodes=len(f.xyz), n_comp=int(f.comp.max(initial=-1)) + 1, cable_um=cable,
        soma_nodes=len(f.xyz) - len(g.xyz), soma_cable_um=cable - cable_g, boundary_nodes=int(boundary.sum()),
        boundary_tips=int((boundary & (g.degree == 1)).sum()), boundary_one_node=int((boundary & (g.degree == 0)).sum()),
        n_comp_kept=int(g.comp.max(initial=-1)) + 1, one_node_comps=int((g.degree == 0).sum()), rerooted=n_rerooted,
        zero_len_edges=int((g.edge_len() == 0).sum()), radius_le0=int((g.radius <= 0).sum()),
        radius_below_floor=int((g.radius < cfg["radius_floor_um"]).sum()),
        n_resampled=len(r.xyz), cable_resampled_um=spacing.sum(), spacing_p50_um=np.median(spacing) if len(spacing) else np.nan,
        spacing_max_um=spacing.max(initial=0.0), n_paths=int(tok.path.max(initial=-1)) + 1, n_tokens=len(tok.k),
        padded_pct=100 * (n_valid < tok.valid.shape[1]).sum() / T, one_node_pct=100 * (n_valid == 1).sum() / T,
        collinear_pct=100 * col.sum() / T, soma_boundary_tokens=int(tok.soma_boundary.sum()),
        offset_max_um=np.abs(tok.feat[..., :3]).max(initial=0.0),
        **{f"sec_{k}": b - a for k, a, b in zip(("soma", "reroot", "resample", "tokenize"), t[:-1], t[1:])})
    return Prepared(tok, r, src_edge, s, col, stats)


# ---------------------------------------------------------------- probe on 1-3 neurons

def load_config(path: str) -> dict:
    """configs/skelmae.yaml, plus the soma source and `soma_exclude_radii` of the fracture generator's config."""
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    with open(cfg["fracture_config"]) as fh:
        frac = yaml.safe_load(fh)
    return cfg | {k: frac[k] for k in ("soma_csv", "soma_exclude_radii")}


def probe_neuron(path: str, cfg: dict) -> tuple[dict, list[dict]]:
    """One neuron -> its row (shapes, counts, seconds) and one row per random crop."""
    body = int(os.path.basename(path).split(".")[0])
    t0 = time.perf_counter()
    f = load_fragments(path, cfg["voxel_um"])
    sec_load = time.perf_counter() - t0
    soma = None
    p = prepare(f, cfg, soma)
    tok, lo, hi = p.tok, f.xyz.min(0), f.xyz.max(0)
    row = dict(body=body, has_soma=soma is not None, **p.stats, sec_load=sec_load,
               shapes=f"feat {tok.feat.shape} center {tok.center.shape} valid {tok.valid.shape}",
               bbox_um=" ".join(f"{a:.1f}..{b:.1f}" for a, b in zip(lo, hi)),
               centers_in_bbox=bool(((tok.center >= lo - EPS) & (tok.center <= hi + EPS)).all()))
    # tokens the soma removal takes away: the same neuron tokenized with its soma
    row["tokens_removed"] = len(prepare(f, cfg, None).tok.k) - len(tok.k) if soma is not None else 0

    crops = []
    rng = np.random.default_rng([cfg["seed"], body])
    for n in (rng.integers(len(p.frags.xyz), size=cfg["n_centers"]).tolist() if len(tok.k) else []):
        t0 = time.perf_counter()
        c = crop(tok, p.frags.xyz[n], cfg["crop_radius_um"], cfg["feat_scale_um"], cfg["max_tokens"])
        sec = time.perf_counter() - t0
        pieces = np.bincount(c.comp[c.prev < 0])  # every piece inside the ball has one token without a predecessor
        crops.append(dict(body=body, node=n, n_tokens=len(c.idx), n_inside=c.n_inside, radius_eff_um=c.radius_eff, n_crop_boundary=int(c.crop_boundary.sum()),
                          n_pieces=int(pieces.sum()), n_comp=int((pieces > 0).sum()), multi_piece=bool((pieces >= 2).any()),
                          n_padded=int((~c.valid.all(1)).sum()), n_soma_boundary=int(c.soma_boundary.sum()), sec=sec))
    return row, crops


def run_probe(cfg: dict, ids: list[str]) -> None:
    rows, crops = [], []
    for body in ids:
        row, cr = probe_neuron(os.path.join(cfg["swc_dir"], f"{body}.swc"), cfg)
        rows.append(row)
        crops += cr
    n, c = pd.DataFrame(rows), pd.DataFrame(crops)
    out = os.path.join(cfg["out_dir"], "probe")
    os.makedirs(out, exist_ok=True)
    n.to_csv(os.path.join(out, "neurons.csv"), index=False)
    c.to_csv(os.path.join(out, "crops.csv"), index=False)

    pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format)
    print(f"step {cfg['step_um']} µm, {cfg['nodes_per_token']} nodes per token, crop radius {cfg['crop_radius_um']} µm, max tokens {cfg['max_tokens']}, "
          f"{cfg['n_centers']} random centers per neuron, seed {cfg['seed']}\n")
    print(n.set_index("body").T.to_string())
    if len(c):
        g = c.groupby("body")
        q = lambda col: g[col].quantile([.5, .9, 1.0]).unstack().rename(columns={.5: f"{col} p50", .9: f"{col} p90", 1.0: f"{col} max"})
        print("\ncrops\n", pd.concat([q("n_tokens"), q("n_inside"), q("n_crop_boundary"), q("n_pieces"),
                                      (100 * (c.n_inside > c.n_tokens).groupby(c.body).mean()).rename("crops at the token limit, %"),
                                      g.radius_eff_um.min().rename("radius_eff min, µm"),
                                      (100 * g.multi_piece.mean()).rename("crops with >= 2 pieces of one component, %"),
                                      (100 * (g.n_padded.sum() / g.n_tokens.sum())).rename("padded tokens, %"),
                                      (1000 * g.sec.mean()).rename("ms per crop")], axis=1).T.to_string())
    print(f"\n-> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["probe"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    a = ap.parse_args()
    run_probe(load_config(a.config), a.ids)


if __name__ == "__main__":
    main()
