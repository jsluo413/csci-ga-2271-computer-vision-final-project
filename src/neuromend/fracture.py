"""Sample cable, side-arm or plane cuts with a separate record of surviving ends."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from .skeleton_fragments import SkeletonFragments, fragments_from_parent

KIND = ("iso", "tip", "side", "branch")
ACTIONS = ("ball", "side", "plane")
TYPES = ("mid", "junction", "side", "plane")


@dataclass
class BreakEnd:
    node: int  # index in the original skeleton
    frag: int  # component label in the cut skeleton
    kind: str  # iso / tip / side / branch, from the degree after all cuts


@dataclass
class Fracture:
    type: str  # mid / junction / side / plane
    event: int  # sampling event; the cables cut by one plane share it
    g: float  # sampled gap length, µm
    removed_len: float  # deleted cable, µm: every deleted edge, including those to the break ends
    removed: (
        np.ndarray
    )  # deleted nodes (original indices), spurs included; may be empty when one edge was deleted
    ends: list[BreakEnd]
    paths: list[
        np.ndarray
    ]  # per pair of ends in itertools.combinations order: original nodes from one end to the other
    junction_xyz: (
        np.ndarray
    )  # (J, 3) deleted nodes where three or more true paths meet; J = 0 for two ends


@dataclass
class FractureResult:
    frags: SkeletonFragments  # the cut skeleton; components relabelled by node count
    orig_node: np.ndarray  # (N',) index of each surviving node in the input
    real_comp: np.ndarray  # (N',) component of each surviving node in the input
    fractures: list[Fracture]
    cable_cut_um: float  # cable where a cut may be placed: large enough real components, outside the soma region
    n_events: int  # sampling events requested
    rejected: dict[str, int]  # per action: sampled cuts that were discarded
    unplaced: dict[str, int]  # per action: events given up after `max_tries`

    def index(self, node) -> np.ndarray:
        """Indices in `frags` of surviving original nodes."""
        return np.searchsorted(self.orig_node, node)


def labeled_pairs(res: FractureResult) -> np.ndarray:
    """(C', C') bool: True where two fragments were one real component, so their connection has a label."""
    rc = np.empty(res.frags.n_comp, np.int64)
    rc[res.frags.comp] = res.real_comp
    return rc[:, None] == rc[None, :]


def gap_pool(path, g_min, g_max):
    """Read gap length and length of the smaller fragment, both in micrometers."""
    with open(path, newline="", encoding="utf-8") as stream:
        pairs = [(float(r["gap_um"]), float(r["cable_small_um"])) for r in csv.DictReader(stream)]
    valid = [
        (gap, length)
        for gap, length in pairs
        if g_min <= gap <= g_max and length >= 0 and np.isfinite(length)
    ]
    if not valid:
        raise ValueError("no usable gap lengths in the configured range")
    return np.asarray(valid)


class _Tree:
    """The original skeleton as plain lists for node-by-node walks, plus what has been cut so far."""

    def __init__(self, f: SkeletonFragments, min_cable_um: float, blocked: np.ndarray):
        self.f, self.blocked = (
            f,
            blocked,
        )  # blocked: (N,) bool, nodes no fracture may delete or end on
        indptr, indices = f.neighbors()
        self.ptr, self.adj = indptr.tolist(), indices.tolist()
        self.X, self.deg = f.xyz.tolist(), f.degree.tolist()
        ok = f.comp_cable() >= min_cable_um  # real components that may be cut
        c, p = f.edges()
        el = f.edge_len()
        keep = ok[f.comp[c]] & ~blocked[c] & ~blocked[p]
        self.eu, self.ev, self.ecum = c[keep], p[keep], np.cumsum(el[keep])
        self.cable = float(self.ecum[-1]) if keep.any() else 0.0
        self.max_edge = float(el.max()) if len(el) else 0.0
        self.branch = np.flatnonzero((f.degree >= 3) & ok[f.comp] & ~blocked)
        self.removed = np.zeros(len(f.xyz), bool)
        self.is_end = np.zeros(len(f.xyz), bool)
        self.cut: set[tuple[int, int]] = set()  # edges deleted on their own, as (low, high)
        self.kd = None

        # cable on the smaller side of each edge that may be cut, were that edge deleted
        par, below, order = f.parent.tolist(), [0.0] * len(f.parent), []
        stack = np.flatnonzero(f.parent < 0).tolist()
        while stack:
            x = stack.pop()
            order.append(x)
            stack += [w for w in self.nb(x) if w != par[x]]
        for x in reversed(order):  # children before parents
            if par[x] >= 0:
                below[par[x]] += below[x] + self.d(x, par[x])
        self.par, self.below, self.total = (
            par,
            below,
            f.comp_cable()[f.comp].tolist(),
        )  # per node: parent, cable below it, cable of its component
        below = np.array(below)[self.eu]
        side = np.minimum(below, f.comp_cable()[f.comp[self.eu]] - below - el[keep])
        at_branch = (f.degree[self.eu] >= 3) | (f.degree[self.ev] >= 3)
        self.by = np.argsort(side, kind="stable")  # edges that may be cut, by smaller-side cable
        self.by_branch = self.by[at_branch[self.by]]  # the same, edges that touch a branch point
        self.side, self.side_branch = side[self.by], side[self.by_branch]

    def nb(self, v: int) -> list[int]:
        return self.adj[self.ptr[v] : self.ptr[v + 1]]

    def d(self, a: int, b: int) -> float:
        return math.dist(self.X[a], self.X[b])

    def edge(self, rng, target: float | None, tol: float, branch: bool = False) -> tuple[int, int]:
        """An edge (u, v) that may be cut.

        target None: drawn in proportion to its length. Otherwise an edge whose smaller side has about
        `target` µm of cable: uniform among those within ±tol (relative), else the nearest one.
        `branch`: only edges that touch a branch point.
        """
        if target is None:
            e = min(int(np.searchsorted(self.ecum, rng.uniform(0, self.cable))), len(self.eu) - 1)
        else:
            by, side = (self.by_branch, self.side_branch) if branch else (self.by, self.side)
            lo, hi = (
                np.searchsorted(side, target * (1 - tol), "left"),
                np.searchsorted(side, target * (1 + tol), "right"),
            )
            if hi > lo:
                e = by[rng.integers(lo, hi)]
            else:
                lo = min(max(lo, 1), len(side) - 1)
                e = by[lo - 1 if target - side[lo - 1] <= side[lo] - target else lo]
        return int(self.eu[e]), int(self.ev[e])

    def point(self, rng, target: float | None, tol: float) -> tuple[int, int, float, float]:
        """A point on cable (see `edge`): edge (u, v), the point's distance from u, the edge length."""
        u, v = self.edge(rng, target, tol)
        length = self.d(u, v)
        return u, v, rng.uniform(0, length), length

    def walk(self, start: int, prev: int, length: float) -> int:
        """Node reached from `start` after `length` of cable, moving away from `prev`; stops at a tip or branch point."""
        walked = 0.0
        while self.deg[start] == 2 and walked < length:
            a, b = self.nb(start)
            nxt = b if a == prev else a
            walked += self.d(start, nxt)
            prev, start = start, nxt
        return start

    def piece(self, w: int, x: int) -> float:
        """Cable (µm) of the piece that holds w once the edge (w, x) is deleted, in the uncut skeleton."""
        return self.below[w] if self.par[w] == x else self.total[x] - self.below[x] - self.d(x, w)

    def take(self, S: list[int], w: int, x: int) -> None:
        """Append to S every node of the piece that holds w once the edge (w, x) is deleted."""
        stack = [(w, x)]
        while stack:
            y, prev = stack.pop()
            S.append(y)
            stack += [(z, y) for z in self.nb(y) if z != prev]

    def absorb(self, S: list[int], min_piece: float, edge=None, fixed=()) -> list[int]:
        """The deleted nodes of a cut, extended over the skeleton spurs next to it.

        S = the cut's nodes, or empty with `edge` = the one edge it deletes. A spur is a piece with less than
        `min_piece` µm of cable. A real break neither leaves spurs behind as fragments nor ends on a branch
        point that only a spur makes. So, never touching a node in `fixed`:
          1. a spur the cut would leave behind is deleted, except the cut's two largest pieces;
          2. at a break end that is a branch point, its spur arms are deleted, except its largest arm.
        """
        inside = set(S)
        ends = (
            [(w, x) for x in S for w in self.nb(x) if w not in inside] if S else [edge, edge[::-1]]
        )
        ends.sort(key=lambda e: -self.piece(*e))
        S = list(S)
        for k, (w, x) in enumerate(ends):
            if w in fixed:
                continue
            if k >= 2 and self.piece(w, x) < min_piece:
                self.take(S, w, x)
            elif self.deg[w] >= 3:
                arms = sorted((y for y in self.nb(w) if y != x), key=lambda y: -self.piece(y, w))
                for y in arms[1:]:
                    if self.piece(y, w) < min_piece:
                        self.take(S, y, w)
        return S

    def make(
        self, S: list[int], edge=None
    ) -> tuple[list[int], tuple[int, int] | None, list[int], float]:
        """A cut (S, edge, ends, removed_len): its deleted nodes, the edge it deletes outright if any, its break ends, its deleted cable."""
        inside, ends, length = set(S), set(edge or ()), self.d(*edge) if edge else 0.0
        for v in S:
            for w in self.nb(v):
                if w not in inside:
                    ends.add(w)
                    length += self.d(v, w)
                elif v < w:
                    length += self.d(v, w)
        return S, edge, sorted(ends), length

    def paths(self, S: list[int], edge, ends: list[int]) -> list[np.ndarray]:
        """Node sequence through the deleted cable between every pair of ends."""
        if edge is not None:
            return [np.array(ends)]
        inside, endset, out = set(S), set(ends), []
        for i, a in enumerate(ends[:-1]):
            prev, stack = {a: a}, [a]
            while stack:
                v = stack.pop()
                for w in self.nb(v):
                    if w in prev:
                        continue
                    if w in inside:
                        prev[w] = v
                        stack.append(w)
                    elif (
                        v != a and w in endset
                    ):  # another break end: record it, do not walk past it
                        prev[w] = v
            for b in ends[i + 1 :]:
                path = [b]
                while path[-1] != a:
                    path.append(prev[path[-1]])
                out.append(np.array(path[::-1]))
        return out

    def valid(self, S: list[int], edge, ends: list[int]) -> bool:
        """A cut must leave two or more break ends, stay out of the blocked nodes, and not touch cable an earlier fracture deleted or ended on."""
        if len(ends) < 2 or self.blocked[S].any() or self.blocked[ends].any():
            return False
        if edge is not None and (min(edge), max(edge)) in self.cut:
            return False
        return not (self.removed[S].any() or self.is_end[S].any() or self.removed[ends].any())

    def commit(self, S: list[int], edge, ends: list[int]) -> None:
        self.removed[S] = True
        self.is_end[ends] = True
        if edge is not None:
            self.cut.add((min(edge), max(edge)))


# Each sampler returns a list of cuts (see _Tree.make), or None when the draw cannot be used.
# target = cable (µm) the smaller side of the cut should have, or None to place the cut uniformly (see _Tree.edge).


def _geodesic_ball(t: _Tree, u: int, v: int, a: float, length: float, r: float) -> list[int]:
    """Nodes within cable distance r of the point that lies `a` from u on the edge (u, v) of length `length`."""
    S, stack = [], [(u, a, v), (v, length - a, u)]
    while stack:
        x, dist, prev = stack.pop()
        if dist <= r:
            S.append(x)
            stack += [(w, dist + t.d(x, w), x) for w in t.nb(x) if w != prev]
    return S


def _ball(t: _Tree, rng, g: float, cfg: dict, target: float | None):
    u, v, a, length = t.point(rng, target, cfg["small_side_tol"])
    ball = _geodesic_ball(
        t, u, v, a, length, g / 2
    )  # empty: no node within reach, the edge itself is deleted
    return [t.make(t.absorb(ball, cfg["min_piece_um"], (u, v)), None if ball else (u, v))]


def _side(t: _Tree, rng, g: float, cfg: dict, target: float | None):
    if not len(t.by_branch):
        return None
    if target is None:  # a branch point and one of its arms, both uniform
        b = int(rng.choice(t.branch))
        first = int(rng.choice(t.nb(b)))
    else:  # the arm starts with an edge whose smaller side has about `target` of cable
        b, first = t.edge(rng, target, cfg["small_side_tol"], branch=True)
        if t.deg[b] < 3 or (t.deg[first] >= 3 and rng.random() < 0.5):
            b, first = first, b
    arm, prev, cur, dist = [], b, first, t.d(b, first)
    while dist <= g:
        if t.deg[cur] != 2:  # the arm reaches a tip or the next branch point within g
            return None
        arm.append(cur)
        a, c = t.nb(cur)
        nxt = c if a == prev else a
        dist += t.d(cur, nxt)
        prev, cur = cur, nxt
    return [
        t.make(
            t.absorb(arm, cfg["min_piece_um"], (b, first), fixed={b}), None if arm else (b, first)
        )
    ]


def _plane(t: _Tree, rng, g: float, cfg: dict, target: float | None):
    f, rho = t.f, cfg["plane_radius_um"]
    u, v, a, length = t.point(rng, target, cfg["small_side_tol"])
    x0 = f.xyz[u] + (f.xyz[v] - f.xyz[u]) * (a / max(length, 1e-12))
    half = cfg["plane_tangent_len_um"] / 2
    n = f.xyz[t.walk(v, u, half)] - f.xyz[t.walk(u, v, half)]
    n /= max(np.linalg.norm(n), 1e-12)
    if t.kd is None:
        t.kd = cKDTree(f.xyz)
    near = np.array(
        t.kd.query_ball_point(x0, rho + t.max_edge), np.int64
    )  # holds both nodes of any edge crossing the disc
    near = near[f.comp[near] == f.comp[u]]
    c = near[f.parent[near] >= 0]
    p = f.parent[c]
    sc, sp = (f.xyz[c] - x0) @ n, (f.xyz[p] - x0) @ n
    cross = (sc * sp <= 0) & (sc != sp)  # the edge meets the plane
    c, p, frac = c[cross], p[cross], sc[cross] / (sc[cross] - sp[cross])
    hit = f.xyz[c] + (f.xyz[p] - f.xyz[c]) * frac[:, None]
    inside = np.linalg.norm(hit - x0, axis=1) <= rho

    todo, bare = set(), []  # one geodesic ball per crossing; bare = crossings with no node in reach
    for ci, pi, fr in zip(c[inside].tolist(), p[inside].tolist(), frac[inside].tolist()):
        length = t.d(ci, pi)
        ball = _geodesic_ball(t, ci, pi, fr * length, length, g / 2)
        todo.update(ball)
        if not ball:
            bare.append((ci, pi))
    cuts = [t.make([], e) for e in bare if e[0] not in todo and e[1] not in todo]
    while todo:  # each connected run of deleted nodes is one cut cable
        S, stack = [], [todo.pop()]
        while stack:
            x = stack.pop()
            S.append(x)
            for w in t.nb(x):
                if w in todo:
                    todo.discard(w)
                    stack.append(w)
        cut = t.make(t.absorb(S, cfg["min_piece_um"]))
        if len(cut[2]) >= 2:  # a run with fewer ends is a twig tip: leave it in place
            cuts.append(cut)
    gone = [x for S, *_ in cuts for x in S]
    if len(gone) != len(set(gone)) or set(gone) & {e for cut in cuts for e in cut[2]}:
        return None  # two cables' cuts ran into each other through a spur
    return cuts if len(cuts) >= cfg["plane_min_cables"] else None


_SAMPLER = {"ball": _ball, "side": _side, "plane": _plane}


def soma_region(
    f: SkeletonFragments, cfg: dict, soma: tuple[np.ndarray, float] | None
) -> np.ndarray:
    """(N,) bool: nodes within `soma_exclude_radii` soma radii of the soma centre. `soma` = (centre µm, radius µm) or None."""
    if soma is None:
        return np.zeros(len(f.xyz), bool)
    return np.linalg.norm(f.xyz - soma[0], axis=1) <= cfg["soma_exclude_radii"] * soma[1]


def fracture(
    f: SkeletonFragments,
    cfg: dict,
    rng: np.random.Generator,
    soma: tuple[np.ndarray, float] | None = None,
    *,
    gap_range_um: tuple[float, float] | None = None,
) -> FractureResult:
    """Cut outside the soma. With a gap range, every pair of surviving ends of a cut
    must have straight-line separation in [lo, hi) µm. The sampled removal length
    is a proposal; only the realized node separations determine acceptance.
    """
    if not cfg["mix"] or set(cfg["mix"]) - set(ACTIONS):
        raise ValueError("expected a mixture of ball, side and plane cuts")
    weights = np.asarray(list(cfg["mix"].values()), float)
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("expected nonnegative cut weights with positive sum")
    if gap_range_um is not None:
        lo, hi = gap_range_um
        if not (0 <= lo < hi < math.inf):
            raise ValueError("gap_range_um requires finite bounds 0 <= lo < hi")
    t = _Tree(f, cfg["min_cable_um"], soma_region(f, cfg, soma))
    pool = gap_pool(cfg["gap_csv"], cfg["g_min"], cfg["g_max"])
    rejected, unplaced = dict.fromkeys(ACTIONS, 0), dict.fromkeys(ACTIONS, 0)
    done = []  # (action, event, g, S, edge, ends, removed_len)
    n_events = 0
    if t.cable > 0:
        n_events = max(cfg["min_events"], int(rng.poisson(cfg["rate_per_mm"] * t.cable / 1000)))
        names = list(cfg["mix"])
        share = np.array([cfg["mix"][k] for k in names], float)
        for event, action in enumerate(rng.choice(names, n_events, p=share / share.sum()).tolist()):
            for _ in range(cfg["max_tries"]):
                gap, small = pool[
                    rng.integers(len(pool))
                ]  # one real baseline gap: its length and its small fragment
                g = (
                    rng.uniform(lo, hi)
                    if gap_range_um is not None
                    else max(float(cfg["g_scale"] * gap - cfg["g_shift"]), 0.0)
                )
                # the cut itself eats g/2 of the smaller side (g for a side arm), so aim that much higher
                target = (
                    float(small) + (g if action == "side" else g / 2)
                    if cfg["place"] == "small_side"
                    else None
                )
                cuts = _SAMPLER[action](t, rng, g, cfg, target)
                if cuts and all(t.valid(S, edge, ends) for S, edge, ends, _ in cuts):
                    if gap_range_um is not None and not all(
                        lo <= t.d(u, v) < hi
                        for _, _, ends, _ in cuts
                        for u, v in combinations(ends, 2)
                    ):
                        rejected[action] += 1
                        continue
                    for S, edge, ends, removed_len in cuts:
                        t.commit(S, edge, ends)
                        done.append((action, event, g, S, edge, ends, removed_len))
                    break
                rejected[action] += 1
            else:
                unplaced[action] += 1

    parent = f.parent.copy()
    for u, v in t.cut:
        parent[u if parent[u] == v else v] = -1
    parent[t.removed[np.maximum(parent, 0)]] = -1
    orig = np.flatnonzero(~t.removed)
    new = np.cumsum(~t.removed) - 1
    par = parent[orig]
    frags = fragments_from_parent(
        f.xyz[orig], f.radius[orig], np.where(par >= 0, new[np.maximum(par, 0)], -1)
    )

    fractures = []
    for action, event, g, S, edge, ends, removed_len in done:
        paths = t.paths(S, edge, ends)
        true_edges = {
            (min(a, b), max(a, b)) for q in paths for a, b in zip(q[:-1].tolist(), q[1:].tolist())
        }
        node, n_edges = np.unique(np.array(sorted(true_edges)), return_counts=True)
        meet = node[n_edges >= 3]  # nodes where the true paths fork
        kind = action if action != "ball" else ("mid" if len(ends) == 2 else "junction")
        fractures.append(
            Fracture(
                kind,
                int(event),
                g,
                removed_len,
                np.array(S, np.int64),
                [
                    BreakEnd(e, int(frags.comp[new[e]]), str(KIND[min(frags.degree[new[e]], 3)]))
                    for e in ends
                ],
                paths,
                f.xyz[meet],
            )
        )
    return FractureResult(
        frags, orig, f.comp[orig], fractures, t.cable, n_events, rejected, unplaced
    )


def check(f: SkeletonFragments, res: FractureResult) -> None:
    """Raise if the cut skeleton and the ground truth disagree."""
    if not (
        np.array_equal(res.frags.xyz, f.xyz[res.orig_node])
        and np.array_equal(res.frags.radius, f.radius[res.orig_node])
    ):
        raise ValueError("surviving node geometry changed")
    if res.frags.n_comp != f.n_comp + sum(len(fr.ends) - 1 for fr in res.fractures):
        raise ValueError("unexpected number of components")
    alive = np.zeros(len(f.xyz), bool)
    alive[res.orig_node] = True
    for fr in res.fractures:
        k = len(fr.ends)
        if k < 2 or len({e.frag for e in fr.ends}) != k or len(fr.paths) != k * (k - 1) // 2:
            raise ValueError("inconsistent end or path count")
        if not alive[[e.node for e in fr.ends]].all() or alive[fr.removed].any():
            raise ValueError("cut membership disagrees with surviving ends")
        if len({int(f.comp[e.node]) for e in fr.ends}) != 1:
            raise ValueError("cut crosses source components")
