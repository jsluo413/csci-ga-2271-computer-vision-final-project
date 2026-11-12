"""Skeleton fragments of one neuron: SWC -> components, tips, and the heal_skeleton baseline gaps.

All lengths are in µm. Component 0 is the one with the most nodes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree


@dataclass
class SkeletonFragments:
    xyz: np.ndarray  # (N, 3) float64, µm
    radius: np.ndarray  # (N,)   float64, µm
    parent: np.ndarray  # (N,)   int64 node index, -1 = root
    comp: np.ndarray  # (N,)   int64 component label, sorted by node count (0 = largest)
    degree: np.ndarray  # (N,)   int64 undirected degree: 0 isolated, 1 tip, 2 side, >=3 branch

    @property
    def n_comp(self) -> int:
        return int(self.comp.max()) + 1

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        child = np.flatnonzero(self.parent >= 0)
        return child, self.parent[child]

    def edge_len(self) -> np.ndarray:
        c, p = self.edges()
        return np.linalg.norm(self.xyz[c] - self.xyz[p], axis=1)

    def comp_cable(self) -> np.ndarray:
        """(C,) cable length per component."""
        c, _ = self.edges()
        return np.bincount(self.comp[c], weights=self.edge_len(), minlength=self.n_comp)

    def neighbors(self) -> tuple[np.ndarray, np.ndarray]:
        """Undirected adjacency as CSR (indptr, indices)."""
        c, p = self.edges()
        n = len(self.xyz)
        a = coo_matrix(
            (np.ones(2 * len(c), bool), (np.r_[c, p], np.r_[p, c])), shape=(n, n)
        ).tocsr()
        return a.indptr, a.indices


def load_fragments(path: str, voxel_um: float) -> SkeletonFragments:
    """Read an SWC with rows `id [type] x y z radius parent` (coordinates in voxels)."""
    a = np.loadtxt(path, comments="#", ndmin=2)
    if not len(a) or a.shape[1] not in (6, 7) or not np.isfinite(voxel_um) or voxel_um <= 0:
        raise ValueError("expected non-empty six- or seven-column SWC and positive voxel size")
    if not np.isfinite(a).all() or not np.equal(a[:, [0, -1]], np.floor(a[:, [0, -1]])).all():
        raise ValueError("expected finite samples with integral node and parent IDs")
    ids, par = a[:, 0].astype(np.int64), a[:, -1].astype(np.int64)
    xyz, radius = a[:, -5:-2] * voxel_um, a[:, -2] * voxel_um

    if np.unique(ids).size != len(ids) or np.any(ids < 0) or np.any(par < -1):
        raise ValueError("node IDs must be unique and nonnegative, with -1 for roots")
    order = np.argsort(ids)
    parent = np.full(len(ids), -1, np.int64)
    has = par >= 0
    pos = np.searchsorted(ids[order], par[has])
    if np.any(pos >= len(ids)) or not np.array_equal(ids[order][pos], par[has]):
        raise ValueError(f"{path}: parent id missing from node ids")
    parent[has] = order[pos]
    return fragments_from_parent(xyz, radius, parent)


def fragments_from_parent(
    xyz: np.ndarray, radius: np.ndarray, parent: np.ndarray
) -> SkeletonFragments:
    """Label components (0 = most nodes) and count degrees for a forest given as parent indices."""
    xyz, radius, parent = np.asarray(xyz, float), np.asarray(radius, float), np.asarray(parent)
    n = len(parent)
    if not n or xyz.shape != (n, 3) or radius.shape != (n,) or parent.shape != (n,):
        raise ValueError("expected N node coordinates, radii and parents")
    if not np.isfinite(xyz).all() or not np.isfinite(radius).all() or np.any(radius < 0):
        raise ValueError("invalid coordinates or radii")
    if parent.dtype.kind not in "iu" or (parent < -1).any() or (parent >= n).any():
        raise ValueError("invalid parent row index")
    parent = parent.astype(np.int64)
    c = np.flatnonzero(parent >= 0)
    g = coo_matrix((np.ones(len(c), bool), (c, parent[c])), shape=(n, n))
    count, lab = connected_components(g, directed=False)
    if np.count_nonzero(parent == -1) != count:
        raise ValueError("parent links contain a cycle")
    rank = np.argsort(-np.bincount(lab), kind="stable")
    relabel = np.empty_like(rank)
    relabel[rank] = np.arange(len(rank))
    degree = np.bincount(np.r_[c, parent[c]], minlength=n)
    return SkeletonFragments(xyz, radius, parent, relabel[lab], degree)


def baseline_gaps(f: SkeletonFragments) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gap edges of neuprint `heal_skeleton`: MST over components on closest node pairs.

    Returns
      big, small: (C-1,) node indices; `big` lies in the component with more nodes.
      D: (C, C) closest node-pair distance between components (inf on the diagonal).
    """
    C = f.n_comp
    order = np.argsort(f.comp, kind="stable")  # nodes grouped by component
    start = np.r_[0, np.cumsum(np.bincount(f.comp))]  # component c = order[start[c]:start[c+1]]
    D = np.full((C, C), np.inf)
    node = np.zeros((C, C), np.int64)  # node[a, b]: node of a closest to b
    for a in range(C - 1):
        ia = order[start[a] : start[a + 1]]
        rest = order[start[a + 1] :]  # all nodes of smaller components
        d, k = cKDTree(f.xyz[ia]).query(f.xyz[rest])
        seg = np.repeat(np.arange(a + 1, C), np.diff(start[a + 1 :]))
        first = np.lexsort((d, seg))[
            start[a + 1 : -1] - start[a + 1]
        ]  # argmin within each component
        b = np.arange(a + 1, C)
        D[a, b] = D[b, a] = d[first]
        node[a, b], node[b, a] = ia[k[first]], rest[first]
    left, right = np.triu_indices(C, 1)
    # SciPy rounds tiny dense weights to zero and treats zero as no edge.
    weights = np.maximum(D[left, right], np.nextafter(0.0, 1.0))
    mst = minimum_spanning_tree(coo_matrix((weights, (left, right)), shape=(C, C))).tocoo()
    a, b = np.minimum(mst.row, mst.col), np.maximum(mst.row, mst.col)
    return node[a, b], node[b, a], D


def other_comp_dist(f: SkeletonFragments) -> np.ndarray:
    """(N,) distance from each node to the nearest node of any other component (inf if one component)."""
    order = np.argsort(f.comp, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(f.comp))]
    d = np.full(len(f.xyz), np.inf)
    for a in range(f.n_comp - 1):
        ia, rest = order[start[a] : start[a + 1]], order[start[a + 1] :]
        d[rest] = np.minimum(d[rest], cKDTree(f.xyz[ia]).query(f.xyz[rest])[0])
        d[ia] = np.minimum(d[ia], cKDTree(f.xyz[rest]).query(f.xyz[ia])[0])
    return d


def tip_gaps(f: SkeletonFragments, big: np.ndarray, small: np.ndarray) -> np.ndarray:
    """(G,) per gap edge: closest distance from a tip (degree <= 1) of either component to any node of the other."""
    trees: dict[int, cKDTree] = {}
    tip = f.degree <= 1
    out = np.empty(len(big))
    for g, (a, b) in enumerate(zip(f.comp[big], f.comp[small])):
        for c in (a, b):
            if c not in trees:
                trees[c] = cKDTree(f.xyz[f.comp == c])
        out[g] = min(
            trees[b].query(f.xyz[tip & (f.comp == a)])[0].min(),
            trees[a].query(f.xyz[tip & (f.comp == b)])[0].min(),
        )
    return out


def outward_dir(f: SkeletonFragments, tip: int, length_um: float, nbr=None) -> np.ndarray:
    """Unit vector leaving the fragment at `tip`, from the chord over the last `length_um` of cable.

    Returns nan(3) when `tip` is not a degree-1 node.
    """
    if f.degree[tip] != 1:
        return np.full(3, np.nan)
    return tip_chord(f.xyz, tip, length_um, nbr if nbr is not None else f.neighbors())


def tip_chord(xyz, tip, length_um, neighbors):
    """Outward chord of a degree-one vertex in the supplied undirected graph."""
    indptr, indices = neighbors
    prev, cur, walked = tip, indices[indptr[tip]], 0.0
    while True:
        walked += np.linalg.norm(xyz[cur] - xyz[prev])
        if walked >= length_um or indptr[cur + 1] - indptr[cur] != 2:
            break
        a, b = indices[indptr[cur] : indptr[cur + 1]]
        prev, cur = cur, (b if a == prev else a)
    v = xyz[tip] - xyz[cur]
    return v / max(np.linalg.norm(v), 1e-12)
