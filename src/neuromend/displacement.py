"""Recount paired attachment decisions under matched ranking objectives."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .competition_metrics import paired_interval
from .whole_score import compare_hits

METHODS = {
    "nsk_distance": "Skeleton MST",
    "distance": "Center distance",
    "dtop": "Top displacement",
    "local": "Top Local",
    "equal_local": "Top wide Local",
    "geometry": "Top Geometry",
    "top1": "Top Context",
    "dmean": "Mean displacement",
    "weighted": "Mean Context",
    "baseline": "Mixed Context",
}
DATASETS = ("hb1.0", "hb0.5", "t030", "rank", "writeback")
CONTRASTS = (("dtop", "local"), ("geometry", "top1"), ("dmean", "weighted"))


def read_settings(path):
    return json.loads(Path(path).read_text())


def matched_config(arm, path="configs/displacement.json"):
    """Change only the model mode under the corresponding ranking protocol."""
    plan = read_settings(path)
    spec = plan["arms"][arm]
    experiment = read_settings(plan["experiment"])
    base = read_settings(experiment["base"])
    base["train"]["modes"] = spec["models"]
    base["train"]["site_rank"] = dict(experiment["site_rank"], mode=spec["mode"])
    return base


def recount(rows, settings, seed="ensemble"):
    """Use the same rows in both arms. Draw whole neurons or type groups together."""
    selected = rows[rows.seed == str(seed)]
    if set(selected.dataset) != set(DATASETS):
        raise ValueError("Missing evaluation cohort or unknown seed")
    hits = {}
    paired = []
    for cohort in DATASETS:
        part = selected[selected.dataset == cohort]
        if (
            part[["group", "body"]].isna().any().any()
            or part.groupby("body").group.nunique().gt(1).any()
        ):
            raise ValueError("Each neuron must have one resampling group")
        for name, frame in [(cohort, part)] + (
            list(part.groupby("subset")) if cohort == "hb1.0" else []
        ):
            modes = list(METHODS)
            if cohort == "rank":
                if frame.nsk_distance.notna().any():
                    raise ValueError("Skeleton MST has no within-pair surface ranking")
                modes.remove("nsk_distance")
            if not frame[modes].isin([0, 1]).all().all():
                raise ValueError("Need a binary outcome in each matched arm")
            hits[f"{name} / {len(frame)}"] = frame[modes].sum()
        for a, b in CONTRASTS:
            delta = compare_hits(part, a, [b]).loc[b].to_dict()
            tab = part[["group", a, b]].rename(columns={a: "previous", b: "correct_site"})
            stats = paired_interval(tab, settings)
            paired.append(dict(cohort=cohort, control=a, model=b, **delta, **stats))
    totals = pd.DataFrame(hits).reindex(list(METHODS)).astype("Int64")
    return totals, pd.DataFrame(paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default="ensemble", help="ensemble or one training seed")
    args = parser.parse_args()
    settings = matched_config("dtop")
    if args.seed != "ensemble" and args.seed not in map(str, settings["train"]["seeds"]):
        parser.error("Choose a seed from the mixed training settings")
    rows = pd.read_csv("data/paired.csv", dtype={"seed": str})
    hits, paired = recount(rows, settings["hard"], args.seed)
    print("Site hits by cohort and denominator", args.seed)
    print(hits.rename(index=METHODS).to_string())
    print()
    print("Paired changes in percentage points with 95% group bootstrap intervals")
    visible = paired[
        [
            "cohort",
            "control",
            "model",
            "fixed",
            "broke",
            "improved",
            "declined",
            "delta",
            "low",
            "high",
        ]
    ].copy()
    for field in ("delta", "low", "high"):
        visible[field] = visible[field].mul(100).round(2)
    print(visible.to_string(index=False))


if __name__ == "__main__":
    main()
