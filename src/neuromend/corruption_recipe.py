"""Draw an explicit family of trial settings from the fitted conditional distributions. No inference of global prevalence."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def recipe(df):
    out = {"purpose": "experimental_conditional_proposals", "unit": "um", "families": {}}
    for (kind, parameter), block in df.groupby(["kind", "parameter"]):
        if not (
            np.isfinite(block.probability).all()
            and (block.probability >= 0).all()
            and np.isclose(block.probability.sum(), 1.0)
            and block.value.is_unique
        ):
            raise ValueError("Not a probability vector")
        cast = str if parameter == "mode" else float
        out["families"].setdefault(kind, {})[parameter] = [
            [cast(row.value), float(row.probability)] for row in block.itertuples()
        ]
    return out


def draw(settings, family, rng):
    """Supply the family explicitly. The family frequencies are not inferred."""
    if family not in ("local", "slab"):
        raise ValueError("Select local or slab, not a cross-family mixture")
    out = {"family": family}
    for name, distribution in settings["families"][family].items():
        values, prob = zip(*distribution)
        out[name] = values[rng.choice(len(values), p=prob)]
    if family == "local":
        if out["mode"] == "graze":
            raise ValueError("Graze is a control")
    else:
        phi = rng.uniform(0, 2 * np.pi)
        out.update(
            delta_x_um=out["shift_um"] * np.cos(phi), delta_y_um=out["shift_um"] * np.sin(phi)
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("settings", type=Path)
    p.add_argument("family", choices=["local", "slab"])
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=610122)
    a = p.parse_args()
    if a.n < 1:
        p.error("Expected a positive number of trials")
    opt = yaml.safe_load(a.settings.read_text())
    rng = np.random.default_rng(a.seed)
    print(pd.DataFrame([draw(opt, a.family, rng) for _ in range(a.n)]).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
