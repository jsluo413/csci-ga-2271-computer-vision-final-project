import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def overlap(real, radius):
    """Same pieces in either order. Maximize one-to-one matches, then minimize distance."""
    p = real.copy()
    p["left"] = np.minimum(p.pa, p.pb)
    p["right"] = np.maximum(p.pa, p.pb)
    matches = []

    def anchors(rows):
        x = rows[["xa", "ya", "za", "xb", "yb", "zb"]].to_numpy().reshape(-1, 2, 3)
        reverse = (rows.pa > rows.pb).to_numpy()
        x[reverse] = x[reverse, ::-1]
        return x

    for (body, a, b), g in p.groupby(["body", "left", "right"]):
        if g.kind.nunique() != 2:
            continue
        l, z = g[g.kind == "local"], g[g.kind == "slab"]
        d = np.linalg.norm(anchors(l)[:, None] - anchors(z)[None, :], axis=-1).max(axis=2)
        ii, jj = linear_sum_assignment(np.where(d < radius, d, radius * (min(d.shape) + 1)))
        for i, j in zip(ii, jj):
            if d[i, j] < radius:
                matches.append(
                    (body, a, b, l.index_in_body.iloc[i], z.index_in_body.iloc[j], d[i, j])
                )
    return pd.DataFrame(matches, columns=["body", "left", "right", "local_id", "slab_id", "max_um"])


def shares(bodies):
    """Alternative allocations of shared sites. Each positive body has equal total mass."""
    d = bodies[bodies.sites > 0]
    return {
        name: ((d.local - fraction * d.shared) / d.sites).mean()
        for name, fraction in [("slab_first", 1), ("split_shared", 0.5), ("local_first", 0)]
    }


def share_uncertainty(bodies, cfg):
    """Resample complete cell types, retaining the observed multiplicities of their bodies."""
    d = bodies[bodies.sites > 0]
    fraction = (d.local - 0.5 * d.shared) / d.sites
    sums = fraction.groupby(d.group).agg(["sum", "size"])
    n = len(sums)
    draw = np.random.default_rng(cfg["seed"]).multinomial(n, np.full(n, 1 / n), cfg["bootstrap"])
    mass, count = (draw @ sums.to_numpy()).T
    low, high = np.quantile(mass / count, [0.025, 0.975])
    return dict(types=n, low=low, high=high)
