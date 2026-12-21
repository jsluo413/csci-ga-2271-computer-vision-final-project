"""Describe two unordered point patches using only their xyz coordinates."""

import numpy as np
from numpy.linalg import norm
from scipy.spatial import cKDTree


def unit(x):
    return x / max(norm(x), 1.0e-10)


def principal(x):
    c = x - x.mean(0)
    w, u = np.linalg.eigh(c.T @ c / len(c))
    return np.sqrt(np.maximum(0, w)), u


def quant(out, prefix, x):
    for value, k in zip(np.percentile(x, [10, 50, 90]), ["10", "50", "90"]):
        out[prefix + "_" + k] = value


def side(x, d):
    out = {}
    axis = principal(x)[1][:, 2]
    if axis @ x.mean(0) < 0:
        axis = -axis
    a = x @ axis
    y = x - a[:, None] * axis
    order = np.argsort(a)
    out["extent_length"] = np.ptp(a)
    out["angle_vertical"] = abs(axis[2])
    out["diam_global"] = np.median(norm(y - np.median(y, axis=0), axis=1)) * 2
    dist, idx = cKDTree(x).query(x, k=16)
    quant(out, "sampling_nn", dist[:, 1])
    quant(out, "sampling_nn16", dist[:, -1])
    # Size of local best-fitting plane residual, defined solely by observed points.
    q = x[idx] - x[idx].mean(1, keepdims=True)
    eig = np.linalg.eigvalsh(q.transpose(0, 2, 1) @ q / idx.shape[1])
    rough = np.sqrt(np.maximum(0, eig[:, 0]))
    quant(out, "surface_rms", rough)
    out["surface_flat"] = np.mean(rough < 0.001)
    rank = np.argsort(d)
    for n in (16, 48, 100):
        part = x[rank[:n]]
        spread, p = principal(part)
        out[f"cap_rms{n}"] = spread[0]
        out[f"cap_width{n}"] = spread[2]
        out[f"cap_ellipticity{n}"] = spread[1] / max(spread[2], 1.0e-9)
        out[f"cap_alignment{n}"] = abs(axis @ p[:, 0])
        out[f"cap_flat{n}"] = np.mean(rough[rank[:n]] < 0.001)
        out[f"cap_z{n}"] = part[:, 2].std()
        out[f"cap_edge{n}"] = np.mean(dist[rank[:n], 4])
    quant(out, "extent_center", norm(x, axis=1))
    centers = []
    for k, ids in enumerate(np.array_split(order, 5)):
        centers.append(x[ids].mean(0))
        out[f"diam_q{k}"] = np.median(norm(y[ids] - np.median(y[ids], axis=0), axis=1)) * 2
    dirs = np.diff(centers, axis=0)
    u = np.array([unit(v) for v in dirs])
    turns = np.arccos(np.clip((u[:-1] * u[1:]).sum(1), -1, 1))
    out["curve_max"] = turns.max()
    out["curve_mean"] = turns.mean()
    out["curve_arm"] = u[0] @ u[-1]
    out["diam_growth"] = out["diam_q0"] / max(out["diam_q3"], 1.0e-8)
    out["diam_taper"] = out["diam_q1"] / max(out["diam_q3"], 1.0e-8)
    return out, axis, x[rank[:12]].mean(0)


def describe(pc):
    """Symmetric under side permutation. Physical units and z orientation retained."""
    x, y = pc.astype(np.float64)
    a = cKDTree(y).query(x)[0]
    b = cKDTree(x).query(y)[0]
    p, u, s = side(x, a)
    q, v, t = side(y, b)
    g = unit(t - s)
    rec = dict(
        gap_closest=min(a.min(), b.min()),
        gap_center=norm(t - s),
        angle_facing=-u @ v,
        angle_lesser=min(-g @ u, g @ v),
        angle_gap_z=abs(g[2]),
        gap_offset=norm((t - s)[:2]),
        gap_z=abs((t - s)[2]),
        gap_mid=norm(t + s) * 0.5,
    )
    for k in [4, 20, 60]:
        rec[f"gap_near{k}"] = np.partition(np.r_[a, b], k)[k]
    for key in p:
        rec[key + "_avg"] = (p[key] + q[key]) / 2
        rec[key + "_diff"] = abs(p[key] - q[key])
    return rec
