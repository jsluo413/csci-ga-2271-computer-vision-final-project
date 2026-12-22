import numpy as np


def paired_interval(a, b, settings):
    """Change in ordered queries, with shared resampling of entire cell-type groups."""
    keys = ["body", "group", "first", "second"]
    diff = a[keys + ["ordered"]].merge(b[keys + ["ordered"]], on=keys, validate="one_to_one")
    if len(diff) != len(a) or len(a) != len(b):
        raise ValueError("Paired controls changed between runs")
    diff["delta"] = diff.ordered_y - diff.ordered_x
    totals = diff.groupby("group").delta.agg(["size", "sum"]).to_numpy()
    rng = np.random.default_rng(settings["stream_seed"])
    ids = rng.integers(len(totals), size=(settings["bootstrap"], len(totals)))
    n, net = totals[ids].sum(1).T
    lo, hi = np.quantile(net / (2 * n), [0.025, 0.975])
    return dict(delta=diff.delta.mean() / 2, low=lo, high=hi)
