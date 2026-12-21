"""Map known pairs of cut surfaces onto a post-cut skeleton. All lengths are in µm."""

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import DisjointSet
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray

    def save(self, path):
        """The observation archive contains only the visible vertices and triangles."""
        np.savez_compressed(path, V=self.vertices, F=self.faces)


@dataclass(frozen=True)
class Skeleton:
    nodes: np.ndarray
    edges: np.ndarray
    vertex_node: np.ndarray


@dataclass(frozen=True)
class CapMapping:
    piece: int
    nearest: int
    vertex: int
    geodesic: int


@dataclass(frozen=True)
class Bridge:
    a: int
    b: int
    status: str


def area(vertices, faces):
    a, b, c = vertices[faces.T]
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def mesh_graph(mesh):
    edges = mesh.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    left, right = np.unique(np.sort(edges, axis=1), axis=0).T
    length = np.linalg.norm(mesh.vertices[left] - mesh.vertices[right], axis=1)
    n = len(mesh.vertices)
    adj = csr_matrix((length, (left, right)), shape=(n, n))
    return adj + adj.T


def vote(ids, weights):
    """Return the index with the most mass, or -1 if no mapped node has support."""
    valid = (ids >= 0) & (weights > 0)
    if not valid.any():
        return -1
    return int(np.bincount(ids[valid], weights=weights[valid]).argmax())


def _spanning_forest(skeleton):
    n = len(skeleton.nodes)
    edges = skeleton.edges
    if np.any((edges < 0) | (edges >= n)):
        raise ValueError("Invalid skeleton edge")
    forest = DisjointSet(range(n))
    for a, b in edges:
        if not forest.merge(a, b):
            raise ValueError("Expected a spanning forest before writeback")
    return forest


def node_owners(skeleton, pieces):
    n = len(skeleton.nodes)
    mapping = skeleton.vertex_node
    if mapping.shape != pieces.shape or np.any((mapping < -1) | (mapping >= n)):
        raise ValueError("Expected one skeleton node or -1 per mesh vertex")
    forest = _spanning_forest(skeleton)
    labels = {}
    for node, piece in zip(mapping, pieces):
        if node >= 0:
            root = forest[node]
            if labels.setdefault(root, piece) != piece:
                raise ValueError("One skeleton tree spans different mesh pieces")
    return np.array([labels.get(forest[i], -1) for i in range(n)], dtype=int)


def map_caps(mesh, caps, skeleton, *, radius_um=0.5, scale_um=0.15):
    """Map cap triangles to existing nodes, restricted to their own mesh component."""
    if min(radius_um, scale_um) <= 0 or not np.isfinite([radius_um, scale_um]).all():
        raise ValueError("Expected positive, finite geodesic parameters")
    adj = mesh_graph(mesh)
    _, pieces = connected_components(adj, directed=False)
    owners = node_owners(skeleton, pieces)
    vertices, faces = mesh.vertices, mesh.faces
    masses = np.bincount(
        faces.ravel(), np.repeat(area(vertices, faces) / 3, 3), minlength=len(vertices)
    )
    mapping = skeleton.vertex_node
    rows = []
    for cap in caps:
        rim = np.unique(cap)
        if not len(rim) or rim[0] < 0 or rim[-1] >= len(vertices):
            raise ValueError("Invalid cap vertices")
        piece = int(pieces[rim[0]])
        if not np.all(pieces[rim] == piece):
            raise ValueError("A cap cannot span pieces")
        same = np.flatnonzero(owners == piece)
        if not len(same):
            rows.append(CapMapping(piece, -1, -1, -1))
            continue

        weights = area(vertices, cap)
        centre = np.average(vertices[cap].mean(axis=1), axis=0, weights=weights)
        distances = np.linalg.norm(skeleton.nodes[same] - centre, axis=1)
        nearest = int(same[distances.argmin()])
        vertex = vote(mapping[cap.ravel()], np.repeat(weights / 3, 3))
        distance = dijkstra(adj, indices=rim, min_only=True, limit=radius_um)
        near = np.isfinite(distance)
        geodesic = vote(mapping[near], masses[near] * np.exp(-distance[near] / scale_um))
        rows.append(CapMapping(piece, nearest, vertex, geodesic))
    return rows


def writeback(skeleton, mappings, pairs, method="nearest"):
    """Return one decision per known cap pair. Only 'written' rows add new edges."""
    if method not in ("nearest", "vertex", "geodesic"):
        raise ValueError(f"Unknown mapping method {method!r}")
    forest = _spanning_forest(skeleton)
    bridges = []
    for left, right in pairs:
        if min(left, right) < 0 or max(left, right) >= len(mappings):
            raise ValueError("Unknown cap")
        a, b = (getattr(mappings[i], method) for i in (left, right))
        if min(a, b) < 0:
            status = "unmapped"
        elif not forest.merge(a, b):
            status = "cycle"
        else:
            status = "written"
        bridges.append(Bridge(a, b, status))
    return bridges
