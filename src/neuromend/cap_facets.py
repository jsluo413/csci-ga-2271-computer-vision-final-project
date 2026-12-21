import numpy as np
from numpy.linalg import norm
from scipy.spatial import Delaunay
from .cap_profiles import frame


def unit2(v):
    return v / max(norm(v), 1.0e-12)


def crest(r, stats, extended, rng, cfg):
    """A broken ridge lies across sections, not at the centre of a repeated fan."""
    core, off, h2, h3, h4, h5, u, v, c, s, e2, e4 = stats
    phi = rng.normal(0, 0.235)
    rot = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
    length = r * np.clip(0.43 + core * 0.70 + rng.uniform(-0.14, 0.16), 0.38, 0.88)
    center = r * np.clip(off, 0.04, 0.36) * rng.normal(0, 0.63, 2)
    # The two slopes can be very different. Both flanks retreat into the shaft.
    slope = np.clip((0.35 + 1.5 * h3) * rng.uniform(0.75, 1.15), 0.48, 1.65)
    positive = slope * rng.uniform(0.70, 1.42)
    negative = slope * rng.uniform(0.70, 1.42)
    if extended:
        positive += 0.62
        negative += 0.62
    half = rng.uniform(0.05, 0.24) * r
    flat = rng.random() < 0.32
    apex = half if flat else half * 0.15
    if cfg.get("variant") == "sector":
        # A ridge is nearly level along one direction. Its circumferential mean
        # depth is about 2/pi times its slope times radius, before the end bevel.
        # Use two radii to avoid extrapolating from a single noisy central ray.
        target = np.clip(0.45 * h2 / 0.32 + 0.55 * h3 / 0.48, 0.24, 1.38)
        gain = np.clip((np.pi / 2) * target / slope, 0.92, 1.56)
        positive *= gain
        negative *= gain
        length *= 1.08
    support = []
    for sign, steepness in ((1, positive), (-1, negative)):
        shift = rng.uniform(-0.35, 0.35)
        tx = length * rng.uniform(0.8, 1.2)
        for i in [-1, 1]:
            support.append([i * tx, sign * apex, rng.uniform(0, 0.004)])
        depth = np.clip(0.62 * r * rng.uniform(0.86, 1.25), 0.029, 0.13)
        for i in [-1, 1]:
            support.append(
                [
                    i * tx * 1.13 + shift * r,
                    sign * (depth + apex),
                    steepness * depth + rng.uniform(0.0, 0.009),
                ]
            )
        if extended:
            for i in [-1, 1]:
                support.append([i * tx * 1.25, sign * 1.38 * r, steepness * 1.36 * r])
    # Close the ridge at its sides independently of the steep flanks.
    for i in [-1, 1]:
        side = 1.36 * r
        height = rng.uniform(0.38, 0.96) * r + (0.115 if extended else 0)
        support.append([i * side, rng.uniform(-0.28, 0.28) * r, height])
    support = np.asarray(support)
    uv = support[:, :2] @ rot + center
    z = support[:, 2]
    z -= z.min()
    if cfg.get("variant") in ("contour", "sector"):
        # A broader flat core on the blunter end. Side-specific tilts come from
        # the first harmonic of the measured end, capped for steep inner walls.
        bevel = np.clip(0.35 + 1.55 * core, 0.45, 1.10)
        long_axis = unit2(uv[1] - uv[0])
        down = np.array([-long_axis[1], long_axis[0]])
        along = (uv - center) @ long_axis
        across = (uv - center) @ down
        shift = np.clip(np.array([u, v]) / 0.28, -0.58, 0.58)
        tilted = along * shift[0] + across * shift[1]
        delta = rng.normal(0, 0.11) * along
        outer = np.minimum(1, norm(uv - center, axis=1) / r)
        # Bound the height gradient near the rim and retain separate apex planes.
        z = np.maximum(0, z * (1.15 - 0.27 * bevel) + (tilted + delta) * (1 - 0.30 * outer))
        z -= z.min()
        if extended:
            z += np.clip(abs(across) / r - 0.28, 0, 1) * rng.uniform(0.055, 0.110)
        else:
            # Let one flank define a flat facet, instead of a universal dome.
            z[:4] *= rng.uniform(0.38, 1.08)
    return uv, z


def ridge_extension(cfg, rng):
    """The proposed extension count, drawn before triangulation or subtraction."""
    contour = cfg.get("variant") in ("contour", "sector")
    return rng.choice(3, p=[0.39, 0.54, 0.07] if contour else [0.53, 0.41, 0.06])


def ridge_mask(normal, r, gap, stats, cfg, rng):
    n = 14
    angle = np.arange(n) * 2 * np.pi / n
    border = 2.28 * r * np.column_stack([np.cos(angle), np.sin(angle)])
    n_extended = ridge_extension(cfg, rng)
    tails = np.zeros(2, bool)
    tails[np.argsort(stats[:, 0])[:n_extended]] = True
    vertices = []
    faces = []
    starts = []
    for j, sign in enumerate((-1, 1)):
        xy, h = crest(r, stats[j], tails[j], rng, cfg)
        good = norm(xy, axis=1) < 2.12 * r
        uv = np.vstack([border, xy[good]])
        skirt = 1.75 if tails[j] else 1.04
        if cfg.get("variant") == "sector":
            skirt += 0.3
        outer = np.full(
            n, np.clip(skirt * r, 0.07, 0.30 if cfg.get("variant") == "sector" else 0.27)
        )
        z = np.minimum(np.r_[outer, h[good]], min(0.35, 3 * r + 0.08))
        tri = Delaunay(uv).simplices
        if len(tri) != 2 * len(uv) - 2 - n:
            raise ValueError("incomplete triangulation")
        start = sum(map(len, vertices))
        starts.append(start)
        faces.append(start + (tri[:, ::-1] if sign < 0 else tri))
        vertices.append(np.column_stack((uv, sign * (gap / 2 + z))))
    a, b = starts
    side = []
    for i in range(n):
        j = (i + 1) % n
        side.extend([(a + i, a + j, b + j), (a + i, b + j, b + i)])
    return np.vstack(vertices) @ frame(normal), np.vstack([*faces, side]), int(n_extended)
