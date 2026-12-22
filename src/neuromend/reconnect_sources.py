"""Training and graph construction share the same ordered sources."""

from pathlib import Path

import pandas as pd


def sources(cfg):
    return ("main", "extra", "expansion") if "expansion" in cfg else ("main", "extra")


def inventory(cfg, population=None):
    """Reject event collisions and leakage before filtering by labels or cloud availability."""
    fields = ["key", "body", "group", "part"]
    frames = {
        name: pd.read_csv(Path(cfg[name]) / "events.csv", usecols=fields, dtype=str)
        for name in sources(cfg)
    }
    data = pd.concat(frames.values(), ignore_index=True)
    if (
        data.isna().any().any()
        or not data.key.is_unique
        or not set(data.part) <= {"fit", "review"}
        or data.groupby("body").group.nunique().gt(1).any()
        or data.groupby("group").part.nunique().gt(1).any()
    ):
        raise ValueError("Duplicate event, invalid split or body/type leakage across sources")
    if population is not None:
        expected = population.reindex(data.body)
        if any(not (expected[k].to_numpy() == data[k].to_numpy()).all() for k in ("part", "group")):
            raise ValueError("Body/type outside the original exploration partition")
    return data
