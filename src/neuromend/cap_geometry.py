"""Blend profiles from other types and build a closed cut mask."""

import numpy as np
from numpy.linalg import norm
from scipy.spatial import Delaunay
from .cap_profiles import frame, unit


def parameters(rows, group, diam, cfg, rng):
    """Blend two nearby calibres from other types. Preserve the pair within each draw."""
    pool = [p for p in rows if p[0] != group]
    if len(pool) < 2:
        raise ValueError("Need at least two independent measurements")
    pool = sorted(pool, key=lambda r: abs(np.log(diam / r[3])))[: cfg["neighbors"]]
    i, j = rng.choice(len(pool), 2, replace=False)
    a, b = pool[i], pool[j]
    lam = cfg["core_blend"]
    h = lam * a[4] + (1 - lam) * b[4]
    if rng.random() < 0.5:
        h = h[::-1]
    return h, dict(ref_one=f"{a[1]}_{a[2]}", ref_two=f"{b[1]}_{b[2]}")


def height_field(uv, stats, r, lim, tail, rng):
    core, offset, h2, h3, h4, h5, u, v, c, s, rough, _ = stats
    # Spatial coordinates follow the local plane of the end, y towards projected z.
    phase = np.arctan2(s, c) * 0.34 + rng.normal(0, 0.28)
    rot = np.array([[np.cos(phase), -np.sin(phase)], [np.sin(phase), np.cos(phase)]])
    center = np.clip(offset, 0.04, 0.4) * r * unit(rng.normal(size=2))
    aspect = np.clip(0.68 - 0.95 * np.hypot(c, s) + rng.normal(0, 0.095), 0.34, 0.88)
    xy = (uv - center) @ rot / r
    rho = norm(xy * np.array([np.sqrt(aspect), 1 / np.sqrt(aspect)]), axis=1)
    heights = np.maximum.accumulate(np.clip([0.0, h2, h3, h4, h5], 0, [0, 0.30, 0.72, 1.05, 1.55]))
    # Do not interpret missing distal surface beyond the rim as observed depth.
    axial = np.interp(rho, [0, 0.32, 0.48, 0.64, 0.80, 1.08], np.r_[heights, heights[-1] + 0.32])
    axial *= np.clip(rng.uniform(0.68, 0.96) * r, 0.03, 0.15)
    if tail:
        axial += rng.uniform(0.11, 0.24) * np.clip((rho - 0.20) / 0.82, 0, 1) ** 1.45
    slope = np.clip(np.array([u, v]) / 0.32, -0.40, 0.40)
    skew = (xy @ slope) * r * np.exp(-(rho**2))
    z = axial + skew + rng.normal(0, np.clip(rough * r, 0.001, 0.008), len(rho))
    z -= z.min()
    return np.minimum(z, lim)


def polar_mask(normal, r, gap, stats, cfg, rng):
    """Closed two-sided polyhedron. Independent irregular interior tessellations share a rim."""
    radius = 2.25 * r
    pitch = rng.uniform(*cfg["pitch_um"])
    n = max(10, int(np.ceil(2 * np.pi * radius / pitch)))
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    border = np.column_stack((np.cos(angle), np.sin(angle))) * radius
    tail_draw = rng.choice(3, p=[0.51, 0.43, 0.06])
    tails = np.zeros(2, bool)
    tails[np.argsort(stats[:, 0])[:tail_draw]] = True
    vertices = []
    faces = []
    starts = []
    for j, sign in enumerate((-1, 1)):
        pitch_j = np.clip(pitch * rng.uniform(0.83, 1.21), 0.032, r * 0.90)
        # Facets are not evenly spaced in azimuth. x and y densities may differ.
        step = np.array([pitch_j, pitch_j * rng.uniform(0.70, 1.14)])
        grid = np.mgrid[-radius : radius : step[0], -radius : radius : step[1]].reshape(2, -1).T
        grid += rng.uniform(0, 1, 2) * step + rng.uniform(-0.29, 0.29, grid.shape) * step
        inside = grid[norm(grid, axis=1) < radius - 0.30 * pitch_j]
        if norm(inside, axis=1).min() > 0.37 * r:
            inside = np.vstack([inside, rng.uniform(-0.15, 0.15, 2) * r])
        uv = np.vstack([border, inside])
        z = height_field(uv, stats[j], r, min(0.385, 3 * r + 0.075), tails[j], rng)
        tri = Delaunay(uv).simplices
        if len(tri) != 2 * len(uv) - 2 - n:
            raise ValueError("incomplete triangulation")
        start = sum(map(len, vertices))
        starts.append(start)
        faces.append(start + (tri[:, ::-1] if sign < 0 else tri))
        vertices.append(np.column_stack([uv, sign * (gap / 2 + z)]))
    a, b = starts
    side = []
    for i in range(n):
        k = (i + 1) % n
        side.extend([(a + i, a + k, b + k), (a + i, b + k, b + i)])
    return np.vstack(vertices) @ frame(normal), np.vstack([*faces, side]), int(tail_draw)
