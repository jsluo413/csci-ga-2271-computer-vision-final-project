"""Area sampling of visible triangle meshes. Coordinates in micrometres."""

import numpy as np
from numpy.linalg import norm


def sample_surface(v, f, density, rng, max_points=None):
    """Uniform samples of a triangle mesh: (points (N, 3) float64, unit face normals (N, 3) float32, area µm²,
    density used). N = round(density * area), lowered to `max_points` when given and smaller. Normals follow the
    face winding (counter-clockwise seen from the side they point to)."""
    a = v[f[:, 0]]
    ab, ac = v[f[:, 1]] - a, v[f[:, 2]] - a
    cr = np.cross(ab, ac)
    dbl = np.linalg.norm(cr, axis=1)  # 2 x face area
    area = float(dbl.sum() / 2)
    n = int(round(density * area))
    if max_points is not None and n > max_points:
        n, density = int(max_points), max_points / area
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.float32), area, float(density)
    cum = np.cumsum(dbl)
    face = np.minimum(
        np.searchsorted(cum, rng.random(n) * cum[-1], side="right"), len(f) - 1
    )  # never a zero-area face
    u, w = rng.random(n), rng.random(n)
    fold = u + w > 1
    u[fold], w[fold] = 1 - u[fold], 1 - w[fold]
    pts = a[face] + u[:, None] * ab[face] + w[:, None] * ac[face]
    nrm = (cr[face] / dbl[face, None]).astype(np.float32)
    return pts, nrm, area, float(density)


def area_sample(x, f, anchor, radius, count, rng):
    """Uniform by surface area *inside* the sphere, including triangles crossing the boundary."""
    q = x - anchor
    low, high = q[f].min(1), q[f].max(1)
    f = f[norm(np.maximum(0, np.maximum(low, -high)), axis=1) <= radius]
    tri = q[f]
    if not len(tri):
        raise ValueError("Empty ball")
    area = 0.5 * norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    if not (0 < area < 1e6):
        raise ValueError("Invalid surface area")
    out = []
    for _ in range(12):
        pts = sample_surface(q, f, 2 * count / area, rng)[0]
        out.append(pts[norm(pts, axis=1) <= radius])
        if sum(map(len, out)) >= count:
            return np.vstack(out)[:count] + anchor
    raise ValueError("Low rejection yield")


def clouds(patches, anchors, opt, rng):
    """[replicate, side, point, xyz] in um. Translation only. No normals, triangle or source IDs."""
    n = opt["points_per_side"]
    r = opt["repeats"]
    center = np.mean(anchors, axis=0)
    pc = (
        np.stack(
            [
                area_sample(x, f, a, opt["radius_um"], r * n, rng).reshape(r, n, 3)
                for (x, f), a in zip(patches, anchors)
            ],
            axis=1,
        )
        - center
    )
    if not np.isfinite(pc).all():
        raise ValueError("Invalid cloud")
    return pc.astype(np.float32)
