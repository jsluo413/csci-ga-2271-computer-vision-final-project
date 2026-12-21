"""Conditional proposal probabilities. Only use information available before a cut."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from .corruption_fit import matrix, discrepancies


def design(plans, kind, bins):
    """Additive log odds for a pool of cut proposals, in a stable column order."""
    tags = ["oblique", "z_local"] if kind == "local" else ["slab"]
    if not plans.kind.eq(kind).all() or not plans["mode"].isin(tags).all():
        raise ValueError("Unexpected proposal family")
    columns = {}
    if kind == "local":
        z = plans["mode"].eq("z_local")
        if not plans.extension.isin([0, 1, 2]).all() or plans.extension[z].ne(0).any():
            raise ValueError("Invalid pre-cut extension count")
        columns["z_local"] = z
        for n in range(3):
            columns[f"oblique_{n}"] = ~z & plans.extension.eq(n)
    for name, edges in bins.items():
        if name not in ("width", "shift", "pre_D", "pre_bend"):
            raise ValueError("Expected a pre-cut parameter")
        x = plans[name].to_numpy(float)
        if not np.isfinite(x).all() or not np.all(np.diff(edges) > 0):
            raise ValueError(name)
        index = np.searchsorted(edges, x, side="right")
        for j in range(len(edges) + 1):
            columns[f"{name}_{j}"] = index == j
    return pd.DataFrame(columns, dtype=float)


def probabilities(plans, recipe):
    """Rows are one fresh pool for ONE body and family. Draw one before cutting."""
    if plans.body.nunique() != 1 or len(plans) != recipe["pool"]:
        raise ValueError("Expected one complete proposal pool")
    x = design(plans, recipe["kind"], recipe["bins"])
    coef = pd.Series(recipe["coefficients"]).reindex(x.columns).to_numpy()
    if not np.isfinite(coef).all():
        raise ValueError("Incomplete coefficients")
    return softmax(x.to_numpy() @ coef)


def response(real, trials, kind):
    """Zero response on failed plans. The last column tracks the hit probability."""
    h, bins = matrix(real, kind)
    ok = trials.reason.eq("ok").to_numpy()
    y = np.zeros((len(trials), h.shape[1] + 1))
    if ok.any():
        y[ok, :-1] = matrix(trials[ok], kind)[0]
        y[ok, -1] = 1
    weights = 1 / real.groupby("body").body.transform("size").to_numpy()
    return h, weights, y, bins


def fit(real, trials, kind, bins, pool, penalty):
    """Minimize squared histogram discrepancies after screening plus L2 shrinkage."""
    if not real.part.eq("fit").all() or not trials.part.eq("fit").all():
        raise ValueError("Fit only on exploration-fit records")
    if not trials.groupby("body").size().eq(pool).all() or not trials.reason.eq("ok").any():
        raise ValueError("Incomplete or empty response")
    t = trials.sort_values(["body", "attempt"])
    h, weights, y, blocks = response(real, t, kind)
    target = np.average(h, axis=0, weights=weights)
    frame = design(t, kind, bins)
    x = frame.to_numpy()

    def objective(beta):
        p = softmax((x @ beta).reshape(-1, pool), axis=1).ravel()
        total = p @ y
        pred = total[:-1] / total[-1]
        err = pred - target
        # Derivative through hit normalization, then through each body's softmax.
        dp = y @ np.r_[err, -err @ pred] / total[-1]
        means = (p * dp).reshape(-1, pool).sum(axis=1)
        grad = x.T @ (p * (dp - np.repeat(means, pool)))
        loss = err @ err / len(blocks) + penalty * (beta @ beta)
        return loss, 2 * (grad / len(blocks) + penalty * beta)

    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return dict(
        kind=kind,
        bins=bins,
        pool=pool,
        penalty=penalty,
        coefficients=dict(zip(frame.columns, result.x.tolist())),
    )


def weights_for(trials, recipe):
    p = pd.Series(index=trials.index, dtype=float)
    for _, g in trials.groupby("body"):
        p.loc[g.index] = probabilities(g, recipe)
    return p.to_numpy()


def compare(real, trials, kind, p, cfg, details):
    """Compare equal-body targets with the expected law of usable outputs."""
    h, w, y, bins = response(real, trials, kind)
    r = np.average(h, axis=0, weights=w)
    q = p @ y
    if not q[-1]:
        raise ValueError("No usable trials")
    s = q[:-1] / q[-1]
    hits = p * y[:, -1]
    # Effective sample size from weights only. Repetition within body/site remains.
    mass = pd.Series(hits, index=trials.index)
    cells = mass.groupby(trials.body).sum().to_numpy()
    sites = mass.groupby([trials.body, trials.proposal]).sum().to_numpy()
    result = dict(
        real=len(real),
        bodies=len(cells),
        attempts=len(trials),
        hits=int(y[:, -1].sum()),
        positive_bodies=(cells > 0).sum(),
        distinct_sites=(sites > 0).sum(),
        yield_rate=q[-1] / p.sum(),
        hit_ess=q[-1] ** 2 / (hits @ hits),
        site_ess=q[-1] ** 2 / (sites @ sites),
        body_ess=q[-1] ** 2 / (cells @ cells),
        **discrepancies(r, s, bins),
    )
    start = 0
    for name, end in bins.items():
        for i in range(start, end):
            details.append(dict(metric=name, bin=i - start, real=r[i], sim=s[i]))
        start = end
    if kind == "local":
        for name, col, cut in [
            ("tail", "tail_count", 1),
            ("both_tails", "tail_count", 2),
            ("collinear", "minor", cfg["high_cos"]),
        ]:
            result["real_" + name] = np.average(real[col] >= cut, weights=w)
            result[name] = np.average(trials[col] >= cut, weights=hits)
    return result


def paired_gain(real, arms, kind, cfg):
    """Paired type-block bootstrap of fixed recipes, preserving failures and repeated sites."""
    groups = pd.Index(real.group.unique())
    votes = []
    for t, p in arms:
        h, w, y, bins = response(real, t, kind)
        if set(t.group) != set(groups):
            raise ValueError("Unpaired type groups")
        if not votes:
            a = np.zeros((len(groups), y.shape[1]))
            np.add.at(a, groups.get_indexer(real.group), np.c_[h, np.ones(len(h))] * w[:, None])
            votes.append(a)
        a = np.zeros_like(votes[0])
        np.add.at(a, groups.get_indexer(t.group), p[:, None] * y)
        votes.append(a)
    rng = np.random.default_rng(cfg["seed"])
    draw = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), cfg["bootstrap"])
    samples = np.array([draw @ v for v in votes])
    samples = samples[:, (samples[:, :, -1] > 0).all(axis=0)]
    obs, base, calibrated = samples[:, :, :-1] / samples[:, :, -1:]
    gain = (np.abs(obs - base) - np.abs(obs - calibrated)).sum(axis=1) / (2 * len(bins))
    return dict(
        groups=len(groups),
        valid=len(gain),
        low=np.quantile(gain, 0.025),
        median=np.median(gain),
        high=np.quantile(gain, 0.975),
    )


def quotas(local_sample, local_yield, slab_yield):
    """Fraction of local attempts needed for a desired fraction among usable samples."""
    if not (0 <= local_sample <= 1 and 0 < local_yield <= 1 and 0 < slab_yield <= 1):
        raise ValueError("Invalid fraction or rate")
    a, b = local_sample / local_yield, (1 - local_sample) / slab_yield
    return a / (a + b)


def sampling_mass(eligible, local_share, hard_share=0.0):
    """Draw one eligible fit event, then a repeat. The caller defines label eligibility.

    Supply one row per event (body, kind, attempt). A hard scenario has its own
    'hard' kind. No redistribution if a requested family is entirely unavailable.
    """
    if (
        not 0 <= local_share <= 1
        or not 0 <= hard_share <= 1
        or not eligible.part.eq("fit").all()
        or eligible.duplicated(["body", "kind", "attempt"]).any()
    ):
        raise ValueError("Require valid shares and unique fit events")
    target = {
        "local": (1 - hard_share) * local_share,
        "slab": (1 - hard_share) * (1 - local_share),
        "hard": hard_share,
    }
    present = set(eligible.kind)
    if not present <= set(target) or any(v > 0 and k not in present for k, v in target.items()):
        raise ValueError("Missing requested family or unexpected events")
    return eligible.kind.map(target) / eligible.groupby("kind").body.transform("size")
