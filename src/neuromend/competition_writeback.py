"""Reconstruct and compare links at fixed cut widths."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .whole_decode import select, Snap
from .whole_score import compare_hits
from .connection_challenge import read_csv


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensemble(root):
    locked = json.loads((root / "locked.json").read_text())["sha256"]
    for name in ("predictions.npz", "review.csv", "config.json"):
        if file_hash(root / name) != locked[name]:
            raise ValueError("Changed scale prediction file " + name)
    cfg = json.loads((root / "config.json").read_text())
    table = read_csv(root / "review.csv")
    values = {}
    with np.load(root / "predictions.npz") as raw:
        for tag in cfg["runs"]:
            values[tag] = np.mean([raw[f"{tag}_{s}"].astype(float) for s in cfg["seeds"]], axis=0)
            if values[tag].shape != (table["size"].sum(), 7) or not np.isfinite(values[tag]).all():
                raise ValueError("Invalid scale predictions")
            if cfg.get("write_seeds"):
                for seed in cfg["seeds"]:
                    values[f"{tag}_{seed}"] = raw[f"{tag}_{seed}"].astype(float)
    return cfg, table, values


def project(forest, fragments, centers, predictions, extra, closure):
    """Choose and snap proposals. Preserve geometric bridges as a separate input.

    extra contains completion fragment pairs, closure their assigned node IDs.
    Both have shape (B,2). Return selected rows and all new edges by node ID.
    """
    if predictions.shape != (len(fragments), 7) or not np.isfinite(predictions).all():
        raise ValueError("Expect one finite logit and two offsets per candidate")
    if closure.shape != extra.shape:
        raise ValueError("A completion edge needs two node IDs")
    if any(
        forest.id_to_index.get(int(node)) is None
        or forest.comp[forest.id_to_index[int(node)]] != frag
        for node, frag in zip(closure.ravel(), extra.ravel(), strict=True)
    ):
        raise ValueError("Completion edge does not match the assigned fragments")
    chosen = select(forest.n_comp, fragments, -predictions[:, 0], extra)
    points = centers[chosen] + predictions[chosen, 1:].reshape(-1, 2, 3)
    nodes = Snap(forest)(fragments[chosen], points)
    return chosen, np.vstack((nodes, closure))


def scores(path):
    rows = pd.read_csv(path)
    return compare_hits(
        rows, "baseline", ["nsk_distance", "baseline", "expanded", "weighted", "top1"]
    )


if __name__ == "__main__":
    for cohort in ("real", "synthetic"):
        print(cohort)
        print(scores(f"data/competition-{cohort}.csv"))
