"""Undirected skeleton graph and cycle membership, independent of file format."""

from dataclasses import dataclass
from scipy.sparse import coo_matrix
import numpy as np


@dataclass
class NskGraph:
    xyz: np.ndarray  # (N, 3) float64, µm
    radius: np.ndarray  # (N,)   float64, µm
    edges: np.ndarray  # (K, 2) int64 node indices, undirected; cycles allowed

    def edge_len(self) -> np.ndarray:
        return np.linalg.norm(self.xyz[self.edges[:, 0]] - self.xyz[self.edges[:, 1]], axis=1)


def loop_edge_mask(n: int, edges: np.ndarray) -> np.ndarray:
    """(K,) bool: the edge lies on a cycle, i.e. it is not a bridge.

    A self-loop and both copies of a duplicate edge count as on a cycle, so the mask is empty exactly when
    `skeleton_stats(...)["loops"]` (K - N + components) is 0. Iterative DFS low-link, no recursion.
    """
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    K = len(edges)
    a = coo_matrix(
        (
            np.r_[np.arange(K), np.arange(K)] + 1,
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(n, n),
    )
    # CSR by hand: coo -> csr would sum the ids of duplicate edges
    order = np.argsort(a.row, kind="stable")
    nbr, eid = a.col[order], a.data[order] - 1
    indptr = np.r_[0, np.cumsum(np.bincount(a.row, minlength=n))]

    disc = np.full(n, -1, np.int64)
    low = np.zeros(n, np.int64)
    nxt = indptr[:-1].copy()  # next adjacency slot to look at, per node
    t = 0
    for root in range(n):
        if disc[root] >= 0:
            continue
        disc[root] = low[root] = t
        t += 1
        stack = [(root, -1)]  # (node, edge it was entered by)
        while stack:
            u, pe = stack[-1]
            if nxt[u] < indptr[u + 1]:
                v, e = int(nbr[nxt[u]]), int(eid[nxt[u]])
                nxt[u] += 1
                if e == pe or v == u:
                    continue
                if disc[v] < 0:
                    disc[v] = low[v] = t
                    t += 1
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
