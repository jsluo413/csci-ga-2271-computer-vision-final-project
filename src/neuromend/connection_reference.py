import numpy as np
from numpy.linalg import norm
from .nsk import loop_edge_mask


class Uncertain(ValueError):
    """An observed event without enough evidence for a supervised edge."""


class Branches:
    def __init__(self, graph):
        self.graph = graph
        self.cyclic = loop_edge_mask(len(graph.xyz), graph.edges)
        self.adj = [[] for _ in graph.xyz]
        for i, (u, v) in enumerate(graph.edges):
            self.adj[u].append((v, i))
            self.adj[v].append((u, i))
        p, q = graph.xyz[graph.edges].transpose(1, 0, 2)
        self.lo, self.hi = np.minimum(p, q), np.maximum(p, q)

    def branch(self, edge):
        """Maximal degree-two chain in stored edge order, with no loop edges."""
        if self.cyclic[edge]:
            raise Uncertain("cyclic_path")

        def extend(u):
            last = edge
            nodes, edges = [u], []
            while len(self.adj[u]) == 2:
                u, last = next((v, i) for v, i in self.adj[u] if i != last)
                if self.cyclic[last]:
                    break
                nodes.append(u)
                edges.append(last)
            return nodes, edges

        a, b = self.graph.edges[edge]
        left, before = extend(a)
        right, after = extend(b)
        return left[::-1] + right, before[::-1] + [edge] + after

    def crossing(self, triangles, origin, tol):
        """All segment/triangle intersections. Coalesce duplicate hits on cap seams."""
        ids = np.flatnonzero(
            (
                (self.hi >= triangles.min((0, 1)) + origin - tol)
                & (self.lo <= triangles.max((0, 1)) + origin + tol)
            ).all(axis=1)
        )
        a, b, c = triangles.transpose(1, 0, 2)
        u, v = b - a, c - a
        hits = []
        for i in ids:
            p, q = self.graph.xyz[self.graph.edges[i]] - origin
            d = q - p
            h = np.cross(d, v)
            det = (u * h).sum(1)
            r = p - a
            g = np.cross(r, u)
            with np.errstate(divide="ignore", invalid="ignore"):
                x, y, t = (r * h).sum(1) / det, (g @ d) / det, (g * v).sum(1) / det
            t = t[(x >= -tol) & (y >= -tol) & (x + y <= 1 + tol) & (t >= -tol) & (t <= 1 + tol)]
            if len(t):
                if t.min() <= tol or t.max() >= 1 - tol or np.ptp(t) > tol:
                    raise Uncertain("ambiguous_intersection")
                hits.append((int(i), p + d * t.mean()))
        if len(hits) != 1:
            raise Uncertain("no_unique_intersection")
        return hits[0]


def patch_origin(graph, site, tolerance):
    """Invert the translation used by the surface window export when saving a patch.

    The NSK interpolation locates the chosen section along the branch. The
    stored mesh is centered on that section's transverse centroid instead.
    """
    a, b = graph.xyz[graph.edges[site.edge]]
    origin = np.array([site.x, site.y, site.z])
    offset = norm(origin - ((1 - site.frac) * a + site.frac * b))
    # The local radius is measured here. 'diameter' uses two other sections.
    if abs(norm(a - b) - site.length) > tolerance or offset > site.radius:
        raise ValueError(f"Surface frame mismatch on edge {site.edge}")
    return origin, offset
