"""Single and double missing slabs on closed tubes with one convex section per plane."""

import itertools

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .oracle_writeback import Mesh, Skeleton, area, map_caps, mesh_graph, writeback


def planes(z, widths):
    """Widths in µm are [cut] or [cut, retained middle, cut]. An empty list is a control."""
    widths = np.asarray(widths, dtype=float)
    if widths.shape not in ((0,), (1,), (3,)) or not np.isfinite(z):
        raise ValueError("Expected a finite centre and zero, one or three widths")
    if not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError("Widths must be finite and positive")
    if not widths.size:
        return np.empty(0)
    return z + np.r_[0.0, widths.cumsum()] - widths.sum() / 2


def _validate_shell(mesh):
    v, f = mesh.vertices, mesh.faces
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("Expected finite xyz coordinates")
    if f.ndim != 2 or f.shape[1] != 3 or not f.size or f.dtype.kind not in "ui":
        raise ValueError("Expected integer triangles")
    if f.min() < 0 or f.max() >= len(v) or (area(v, f) <= 0).any():
        raise ValueError("Invalid triangle")
    edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, group, count = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    direction = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    if (count != 2).any() or np.bincount(group.ravel(), weights=direction).any():
        raise ValueError("Expected a closed, consistently oriented surface")


def _halfspace(mesh, z, below):
    vertices = mesh.vertices
    keep = vertices[:, 2] < z if below else vertices[:, 2] > z
    ids = np.flatnonzero(keep)
    remap = np.full(len(vertices), -1, dtype=int)
    remap[ids] = np.arange(len(ids))
    points, triangles, crossings, rim = list(vertices[ids]), [], {}, {}
    for i, j, k in mesh.faces:
        polygon = []
        for a, b in ((i, j), (j, k), (k, i)):
            if keep[a]:
                polygon.append(remap[a])
            if keep[a] == keep[b]:
                continue
            key = min(a, b), max(a, b)
            if key not in crossings:
                delta = vertices[b] - vertices[a]
                point = vertices[a] + (z - vertices[a, 2]) / delta[2] * delta
                point[2] = z
                crossings[key] = len(points)
                points.append(point)
            polygon.append(crossings[key])
        for t in range(1, len(polygon) - 1):
            triangles.append((polygon[0], polygon[t], polygon[t + 1]))
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            if min(a, b) >= len(ids):
                rim[b] = a

    if not rim:
        raise ValueError("Cut plane does not cross the tube")
    head = min(rim)
    loop = [head]
    while loop[-1] in rim:
        loop.append(rim.pop(loop[-1]))
    if rim or loop[-1] != head or len(loop) < 4:
        raise ValueError("Expected one simple boundary loop")
    ring = np.asarray([points[i] for i in loop[:-1]])
    step = np.roll(ring, -1, axis=0) - ring
    turn = np.cross(step, np.roll(step, -1, axis=0))[:, 2]
    if (turn > 1e-12).any() and (turn < -1e-12).any():
        raise ValueError("Only convex cross sections are supported")
    centre = ring.mean(axis=0)
    centre[2] = z
    triangles.extend((a, b, len(points)) for a, b in itertools.pairwise(loop))
    points.append(centre)
    return Mesh(np.asarray(points), np.asarray(triangles))


def cut(mesh, bounds):
    """Return only the visible mesh after clipping and sealing each cut surface."""
    _validate_shell(mesh)
    bounds = np.asarray(bounds, dtype=float)
    if (
        bounds.shape not in ((0,), (2,), (4,))
        or not np.isfinite(bounds).all()
        or (np.diff(bounds) <= 0).any()
    ):
        raise ValueError("Expected disjoint ordered slab boundaries")
    if np.isin(mesh.vertices[:, 2], bounds).any():
        raise ValueError("Move the plane away from existing vertices")
    for lo, hi in bounds.reshape(-1, 2):
        low = _halfspace(mesh, lo, below=True)
        high = _halfspace(mesh, hi, below=False)
        mesh = Mesh(
            np.vstack([low.vertices, high.vertices]),
            np.vstack([low.faces, high.faces + len(low.vertices)]),
        )
        _validate_shell(mesh)
    return mesh


def reference_caps(mesh, path, bounds):
    """Validate a single pre-cut centreline crossing per cap, after observation processing."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or not np.isfinite(path).all():
        raise ValueError("Invalid reference path")
    if np.isin(path[:, 2], bounds).any():
        raise ValueError("Reference node on a cut plane")
    caps = []
    for z in bounds:
        crossings = np.flatnonzero(np.diff(path[:, 2] < z))
        if len(crossings) != 1:
            raise ValueError("Unresolved reference crossing")
        i = crossings[0]
        step = path[i + 1] - path[i]
        q = path[i] + (z - path[i, 2]) / step[2] * step
        cap = mesh.faces[(mesh.vertices[mesh.faces, 2] == z).all(axis=1)]
        tri = mesh.vertices[cap]
        signed = np.cross(np.roll(tri, -1, axis=1) - tri, q - tri)[:, :, 2]
        inside = (signed >= -1e-12).all(axis=1) | (signed <= 1e-12).all(axis=1)
        if not inside.any():
            raise ValueError("Reference crossing outside the cut surface")
        caps.append(cap)
    return caps, [(i, i + 1) for i in range(0, len(caps), 2)]


def tube():
    """An octagonal tube whose centre spans both cuts without any original vertices."""
    theta = np.arange(8) * np.pi / 4
    levels = np.r_[np.linspace(-2.0, -0.4, 8), np.linspace(0.4, 2.0, 8)]
    ring = np.column_stack([0.15 * np.cos(theta), 0.15 * np.sin(theta)])
    vertices = np.vstack([np.column_stack([ring, np.full(8, z)]) for z in levels])
    faces = []
    top = len(vertices) - 8
    for i in range(1, 7):
        faces.extend([(0, i + 1, i), (top, top + i, top + i + 1)])
    for base in range(0, top, 8):
        for i in range(8):
            a, b = base + i, base + (i + 1) % 8
            faces.extend([(a, b, b + 8), (a, b + 8, a + 8)])
    return Mesh(vertices, np.array(faces))


def tube_skeleton(mesh, min_vertices):
    """Axis fit for this straight tube fixture using only the observed mesh."""
    if min_vertices < 1:
        raise ValueError("Expected a positive component threshold")
    count, labels = connected_components(mesh_graph(mesh), directed=False)
    mapping = np.full(len(mesh.vertices), -1, dtype=int)
    nodes, edges = [], []
    for label in range(count):
        rows = np.flatnonzero(labels == label)
        if len(rows) < min_vertices:
            continue
        xyz = mesh.vertices[rows]
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        size = max(2, int(np.ceil((hi[2] - lo[2]) / 0.2)) + 1)
        centres = np.tile((lo + hi) / 2, (size, 1))
        centres[:, 2] = np.linspace(lo[2], hi[2], size)
        start = len(nodes)
        mapping[rows] = start + cKDTree(centres).query(xyz)[1]
        edges.extend((a, a + 1) for a in range(start, start + size - 1))
        nodes.extend(centres)
    return Skeleton(
        np.asarray(nodes).reshape(-1, 3), np.asarray(edges, int).reshape(-1, 2), mapping
    )


def main():
    print("case    min_vertices  pieces  nearest  vertex  geodesic")
    for name, widths, threshold in [
        ("single", [0.12], 50),
        ("double", [0.08, 0.12, 0.08], 50),
        ("double", [0.08, 0.12, 0.08], 1),
    ]:
        bounds = planes(0.0, widths)
        observed = cut(tube(), bounds)
        skeleton = tube_skeleton(observed, threshold)
        caps, pairs = reference_caps(observed, [[0, 0, -2], [0, 0, 2]], bounds)
        mappings = map_caps(observed, caps, skeleton)
        scores = []
        for method in ("nearest", "vertex", "geodesic"):
            results = writeback(skeleton, mappings, pairs, method)
            scores.append(f"{sum(r.status == 'written' for r in results)}/{len(results)}")
        n = connected_components(mesh_graph(observed), directed=False, return_labels=False)
        print(f"{name:7s} {threshold:12d}  {n:6d}  " + "      ".join(scores))


if __name__ == "__main__":
    main()
