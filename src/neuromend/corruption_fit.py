"""Refit conditional sampling weights from observed per-attempt histograms."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize
from scipy.special import softmax

from .corruption_recipe import recipe


def matrix(df, kind):
    # Predeclared distance in observable space; RMS is diagnostic only.
    cuts = (
        {
            "gap": [0.10, 0.16, 0.24],
            "tail_count": [0.5, 1.5],
            "minor": [0.9, 0.95],
            "D": [0.14, 0.22, 0.32],
        }
        if kind == "local"
        else {
            "gap": [0.10, 0.15],
            "offset": [0.04, 0.08, 0.15],
            "resid": [0.04, 0.08, 0.15],
            "D": [0.22, 0.35, 0.5],
        }
    )
    arrays = []
    names = []
    for name, bins in cuts.items():
        col = df[name].to_numpy(float)
        if not np.isfinite(col).all():
            raise ValueError(name)
        arrays.append(np.eye(1 + len(bins))[np.searchsorted(bins, col, side="right")])
        names.append(name)
    # Also constrain the joint distribution of gap with taper or axis residual.
    j = 1 if kind == "local" else 2
    arrays.append((arrays[0][:, :, None] * arrays[j][:, None, :]).reshape(len(df), -1))
    names.append("gap_x_" + names[j])
    return np.hstack(arrays), dict(zip(names, np.cumsum([a.shape[1] for a in arrays])))


def measure(kind, target, attempts, obs):
    modes = (
        sorted(attempts["mode"].unique()) if kind == "local" else sorted(attempts["shift"].unique())
    )
    widths = sorted(attempts.width.unique())
    var = "mode" if kind == "local" else "shift"
    desc, bins = matrix(target, kind)
    response, _ = matrix(obs, kind)
    # Each neuron gets one vote on the real side. On the simulation side each
    # trial gets either no vote or one vote shared among the selected locations.
    real_weight = 1 / target.groupby("body").body.transform("size").to_numpy()
    indices = np.array(
        [widths.index(v) * len(modes) + modes.index(s) for v, s in zip(obs.width, obs[var])]
    )
    support = obs.groupby(["body", "width", var]).body.transform("size").to_numpy()
    cases = np.array(
        [
            widths.index(v) * len(modes) + modes.index(s)
            for v, s in zip(attempts.width, attempts[var])
        ]
    )
    if attempts.duplicated(["body", "width", var]).any():
        raise ValueError("Duplicated event")
    group_ids = sorted(set(target.group) | set(attempts.group))

    def ids(frame):
        return pd.Index(group_ids).get_indexer(frame.group)

    ri, si, ti = map(ids, [target, obs, attempts])

    def resample(counts):
        real = np.average(desc, axis=0, weights=real_weight * counts[ri])
        totals = np.bincount(cases, weights=counts[ti], minlength=len(widths) * len(modes))
        weights = counts[si] / support
        out = np.zeros((len(totals), desc.shape[1] + 1))
        np.add.at(out, indices, np.c_[response, np.ones(len(obs))] * weights[:, None])
        out = out / np.maximum(totals[:, None], 1)
        return real, out

    return widths, modes, bins, group_ids, resample


def predictions(logits, rates, nw):
    weights = np.outer(softmax(logits[:nw]), softmax(logits[nw:])).ravel()
    total = weights @ rates
    return total[:-1] / max(1.0e-12, total[-1]), total[-1]


def fit(real, rates, nw, nm, penalty=0.003):
    # Conditional expected histograms, normalized AFTER losses. Fit independent
    # width and intervention marginals. Zero logits give uniform trial allocation.
    def objective(z):
        u, v = softmax(z[:nw]), softmax(z[nw:])
        prob = np.outer(u, v).ravel()
        q = prob @ rates
        total = max(q[-1], 1.0e-12)
        residual = q[:-1] / total - real
        grad = 2 * (rates @ np.r_[residual, -residual @ (q[:-1] / total)]) / total
        w = grad.reshape(nw, nm)
        a, b = w @ v, u @ w
        jac = np.r_[u * (a - u @ a), v * (b - v @ b)]
        return residual @ residual / 5 + penalty * (z @ z), jac / 5 + 2 * penalty * z

    r = minimize(
        objective, np.zeros(nw + nm), method="L-BFGS-B", jac=True, bounds=[(-4, 4)] * (nw + nm)
    )
    if not r.success:
        raise RuntimeError(r.message)
    return r.x


def discrepancies(real, generated, bins):
    out = {}
    start = 0
    for name, end in bins.items():
        out[name] = np.abs(real[start:end] - generated[start:end]).sum() / 2
        start = end
    out["mean_tv"] = np.mean(list(out.values()))
    return out


def calibrate(dataset):
    rows, weights = [], []
    for kind in ("local", "slab"):
        config = dataset[kind]
        widths, modes, bins = config["widths"], config["modes"], config["bins"]
        nw, nm = len(widths), len(modes)
        data = config["sets"]
        for name in ("fit", "review", "extra"):
            part = data[name]
            target = np.asarray(part["target"], float)
            rates = np.asarray(part["rates"], float)
            if rates.shape != (nw * nm, len(target) + 1) or len(target) != max(bins.values()):
                raise ValueError("Invalid response matrix")
            if (
                not np.isfinite(target).all()
                or not np.isfinite(rates).all()
                or (target < 0).any()
                or (rates < 0).any()
                or rates[:, -1].sum() <= 0
            ):
                raise ValueError("Invalid measurements")
            start = 0
            for stop in bins.values():
                if not np.isclose(target[start:stop].sum(), 1) or not np.allclose(
                    rates[:, start:stop].sum(axis=1), rates[:, -1]
                ):
                    raise ValueError("Histogram and detection rate disagree")
                start = stop
            if name == "fit":
                logits = fit(target, rates, nw, nm)
                for param, values, probs in [
                    ("width_um", widths, softmax(logits[:nw])),
                    ("mode" if kind == "local" else "shift_um", modes, softmax(logits[nw:])),
                ]:
                    for value, prob in zip(values, probs):
                        weights.append(
                            {"kind": kind, "parameter": param, "value": value, "probability": prob}
                        )
            row = {"kind": kind, "subset": name}
            for label, values in [("uniform", np.zeros_like(logits)), ("fitted", logits)]:
                proposed, _ = predictions(values, rates, nw)
                row[label] = discrepancies(target, proposed, bins)["mean_tv"]
            rows.append(row)
    return pd.DataFrame(rows), recipe(pd.DataFrame(weights))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/calibration.json"))
    p.add_argument("--output", type=Path, help="Write sampler settings to a new YAML file")
    args = p.parse_args()
    table, settings = calibrate(json.loads(args.data.read_text()))
    print(table.to_string(index=False, float_format=lambda n: f"{n:.3f}"))
    if args.output:
        with args.output.open("x") as f:
            yaml.safe_dump(settings, f, sort_keys=False)


if __name__ == "__main__":
    main()
