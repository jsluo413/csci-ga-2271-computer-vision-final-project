"""Expected coverage for a distance-sorted pool of visible sites."""

from math import comb, floor
import numpy as np


def missed(total, marked, slots):
    """Probability of missing all marked locations without replacement."""
    return comb(total - marked, slots) / comb(total, slots)


def allocation(near, far, budget, weight):
    """Unbiased rounding of the requested near quota, subject to availability."""
    if not budget:
        return [(0, 0, 1.0)]
    target = budget * weight * near / (weight * near + far)
    target = min(near, max(budget - far, target))
    low = floor(target)
    frac = target - low
    draws = [(low, budget - low, 1 - frac)]
    if frac:
        draws.append((low + 1, budget - low - 1, frac))
    return draws


def coverage(piece, distance, thin, nsk, small, budget, cutoff, weight, guard):
    """Expected number of included locations or distinct pieces for one query."""
    near = distance <= cutoff
    # With guard, reserve the nearest location of each piece in distance order.
    fixed = np.zeros(len(piece), dtype=bool)
    if guard:
        first = np.unique(piece, return_index=True)[1]
        fixed[np.sort(first)[:budget]] = True
    available = ~fixed
    n, f = int(sum(near & available)), int(sum(~near & available))
    k = min(budget - int(sum(fixed)), n + f)
    if weight is None:
        draws = None  # simple random sample, not a fixed split across bins
    else:
        draws = allocation(n, f, k, weight)

    def hit(a, b):
        if draws is None:
            return 1 - missed(n + f, a + b, k)
        return 1 - sum(p * missed(n, a, u) * missed(f, b, v) for u, v, p in draws)

    pn, pf = hit(1, 0) if n else 0.0, hit(0, 1) if f else 0.0
    out = {}
    for name, mask in [("near", near), ("far", ~near), ("far_thin", ~near & thin)]:
        out[name] = (
            int(sum(mask)),
            float(np.where(fixed, 1.0, np.where(near, pn, pf))[mask].sum()),
        )
    assert np.isclose(out["near"][1] + out["far"][1], min(budget, len(piece)))
    data = {name: [] for name in ("pieces", "far_pieces", "no_nsk", "small")}
    for p in np.unique(piece):
        idx = piece == p
        a, b = int(sum(idx & near)), int(sum(idx & ~near))
        prob = 1.0 if np.any(fixed & idx) else hit(a, b)
        data["pieces"].append(prob)
        if not a:
            data["far_pieces"].append(prob)
        if nsk[p] == 0:
            data["no_nsk"].append(prob)
        if small[p]:
            data["small"].append(prob)
    out.update({name: (len(v), sum(v)) for name, v in data.items()})
    return out
