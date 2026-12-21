"""First-hit surface profiles in a frame aligned to the gap."""

import numpy as np
from numpy.linalg import norm


def unit(x):
    return x / max(norm(x), np.finfo(float).eps)


def frame(normal):
    """The first axis runs across sections. The second follows projected z."""
    n = unit(np.asarray(normal, float))
    axis = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.97 else np.array([0.0, 1.0, 0.0])
    u = unit(np.cross(axis, n))
    return np.stack([u, np.cross(n, u), n])


def ray_heights(v, f, xy, lower, upper):
    """Piecewise linear first surface seen from positive z. Uncovered rays stay unknown."""
    a, b, c = v[f].transpose(1, 0, 2)
    u = b - a
    w = c - a
    det = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
    keep = (abs(det) > 1.0e-12) & (np.maximum.reduce([a[:, 2], b[:, 2], c[:, 2]]) >= lower)
    a, u, w, det = a[keep], u[keep], w[keep], det[keep]
    if not len(a):
        return np.full(len(xy), np.nan)
    dx = xy[:, 0, None] - a[None, :, 0]
    dy = xy[:, 1, None] - a[None, :, 1]
    r = (dx * w[:, 1] - dy * w[:, 0]) / det
    s = (dy * u[:, 0] - dx * u[:, 1]) / det
    z = a[:, 2] + r * u[:, 2] + s * w[:, 2]
    ok = (r >= -1.0e-9) & (s >= -1.0e-9) & (r + s <= 1 + 1.0e-9) & (z >= lower) & (z <= upper)
    ans = np.max(np.where(ok, z, -np.inf), axis=1)
    return np.where(np.isfinite(ans), ans, np.nan)


def coefficients(h, angles):
    """Low angular harmonics. Retain heterogeneous sectors without storing donor vertices."""
    out = []
    B = np.stack(
        [
            np.ones_like(angles),
            np.cos(angles),
            np.sin(angles),
            np.cos(2 * angles),
            np.sin(2 * angles),
        ],
        axis=1,
    )
    for values in h:
        ok = np.isfinite(values)
        if ok.sum() >= len(angles) * 0.66:
            y = values[ok]
            b = np.linalg.lstsq(B[ok], np.clip(y, *np.quantile(y, [0.05, 0.95])), rcond=None)[0]
            err = np.median(abs(y - B[ok] @ b))
            out.append([*b, err, ok.mean()])
        else:
            out.append([np.nan] * 6 + [ok.mean()])
    return np.asarray(out)
