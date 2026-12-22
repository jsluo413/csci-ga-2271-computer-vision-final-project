"""Connected components, stable node IDs and distances along visible cable."""

import heapq
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


class RawNskForest:
    """Clean undirected simple-graph view of an original NSK (cycles allowed)."""

    def __init__(self, xyz: np.ndarray, radius: np.ndarray, edges: np.ndarray, ids: np.ndarray):
        self.xyz = np.ascontiguousarray(xyz, dtype=np.float64)
        self.radius = np.ascontiguousarray(radius, dtype=np.float64)
        self.ids = np.asarray(ids, dtype=np.int64)
        n = len(self.xyz)
        if self.xyz.shape != (n, 3) or not np.isfinite(self.xyz).all():
            raise ValueError("expected finite (N, 3) coordinates")
        if len(self.ids) != n or len(np.unique(self.ids)) != n:
            raise ValueError("expected unique sample IDs matching xyz length")
        e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        if len(e):
            keep = e[:, 0] != e[:, 1]
            e = e[keep]
            u = np.minimum(e[:, 0], e[:, 1])
            v = np.maximum(e[:, 0], e[:, 1])
            uv = np.unique(np.column_stack([u, v]), axis=0)
            rows = np.r_[uv[:, 0], uv[:, 1]]
            cols = np.r_[uv[:, 1], uv[:, 0]]
        else:
            uv = np.empty((0, 2), dtype=np.int64)
            rows = np.empty(0, dtype=np.int64)
            cols = np.empty(0, dtype=np.int64)
        self.undirected_edges = uv
        order = np.argsort(rows, kind="stable")
        self._indptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))].astype(np.int64)
        self._indices = cols[order].astype(np.int64)
        adj = csr_matrix(
            (np.ones(len(rows), dtype=bool), self._indices, self._indptr), shape=(n, n)
        )
        _, lab = connected_components(adj, directed=False)
        # Number fragments in decreasing order of node count (0 = largest).
        rank = np.argsort(-np.bincount(lab), kind="stable")
        relabel = np.empty_like(rank)
        relabel[rank] = np.arange(len(rank))
        self.comp = relabel[lab].astype(np.int64)
        self.degree = np.diff(self._indptr).astype(np.int64)
        self.comp_sizes = np.bincount(self.comp)
        if len(uv):
            elen = np.linalg.norm(self.xyz[uv[:, 0]] - self.xyz[uv[:, 1]], axis=1)
            self.comp_cable = np.bincount(self.comp[uv[:, 0]], weights=elen, minlength=self.n_comp)
        else:
            self.comp_cable = np.zeros(self.n_comp, dtype=np.float64)
        self.id_to_index = {int(sid): i for i, sid in enumerate(self.ids)}

    @property
    def n_comp(self) -> int:
        return int(self.comp.max()) + 1 if len(self.comp) else 0

    def neighbors(self) -> tuple[np.ndarray, np.ndarray]:
        return self._indptr, self._indices


def skeleton_distances_within(
    ptr: np.ndarray, adj: np.ndarray, xyz: np.ndarray, start: int, radius_um: float
) -> dict[int, float]:
    """Shortest-path distances along visible skeleton from `start` up to `radius_um` (handles cycles)."""
    s = int(start)
    dist = {s: 0.0}
    pq = [(0.0, s)]
    limit = float(radius_um) + 1e-12
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, np.inf):
            continue
        for k in range(int(ptr[u]), int(ptr[u + 1])):
            v = int(adj[k])
            nd = d + float(np.linalg.norm(xyz[v] - xyz[u]))
            if nd <= limit and nd < dist.get(v, np.inf):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def components(count, ends):
    a, b = np.asarray(ends, int).reshape(-1, 2).T
    matrix = coo_matrix((np.ones(len(a)), (a, b)), shape=(count, count))
    return connected_components(matrix, directed=False)[1]


def bridge_vertices(vertices, owner, groups):
    """Euclidean MST between disconnected groups, measured on the visible vertices.

    Prim starts at the largest group and only queries vertices still outside the
    tree. Negative group IDs are excluded (e.g. pieces without skeleton nodes).
    """
    label = np.asarray(groups)[owner]
    counts = np.bincount(label[label >= 0])
    if len(counts) <= 1:
        return np.empty((0, 2), int)
    start = counts.argmax()
    inside = np.flatnonzero(label == start)
    outside = np.flatnonzero((label >= 0) & (label != start))
    dist = np.full(len(outside), np.inf)
    parent = np.full(len(outside), -1)
    pairs = []
    while len(outside):
        d, j = cKDTree(vertices[inside]).query(vertices[outside])
        improve = d < dist
        dist[improve] = d[improve]
        parent[improve] = inside[j[improve]]
        i = dist.argmin()
        pairs.append((parent[i], outside[i]))
        added = label[outside] == label[outside[i]]
        inside = outside[added]
        outside, dist, parent = outside[~added], dist[~added], parent[~added]
    return np.asarray(pairs, int).reshape(-1, 2)
