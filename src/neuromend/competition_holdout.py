"""Check enrollment before grouping verified and open competition outcomes."""

from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import competition_metrics as report
from . import reconnect_eval as scoring
from .connection_index import event_arrays
from .reconnect_data import Event


def load(path):
    return json.loads(path.read_text())


def check_enrollment(pop, events, run, cfg):
    """Even neurons without any successfully labelled cuts must respect the split."""
    fit = scoring.table(run / "fit.csv")
    if cfg.get("hard", {}).get("loss_share", 0):
        hard = scoring.table(run / "hard_fit.csv")
        if not hard.part.eq("fit").all():
            raise ValueError("Invalid auxiliary enrollment")
        fit = pd.concat([fit, hard], ignore_index=True)
    if fit.empty or fit[["body", "group"]].isna().any().any():
        raise ValueError("Incomplete fit enrollment")
    for column, held in [("body", pop.body), ("group", pop.group), ("key", events.key)]:
        collision = set(held).intersection(fit[column])
        if collision:
            raise ValueError(f"{run} overlaps review {column}: {sorted(collision)}")
    return dict(
        run=str(run),
        train_bodies=fit.body.nunique(),
        train_types=fit.group.nunique(),
        review_bodies=pop.body.nunique(),
        review_types=pop.group.nunique(),
    )


def cohort(root, plan, runs):
    pop, events = (scoring.table(root / f"{name}.csv") for name in ("population", "events"))
    if (
        pop.empty
        or not pop.body.is_unique
        or pop[["body", "group"]].isna().any().any()
        or not pop.part.eq("review").all()
        or not events.part.eq("review").all()
        or not events.family.eq("competition").all()
        or not events.key.is_unique
        or not events.body.map(pop.set_index("body").group).eq(events.group).all()
    ):
        raise ValueError("Expected a review-only competition cohort")
    graph = load(root / "graph" / "config.json")
    if Path(graph["expansion"]).resolve() != root.resolve():
        raise ValueError("Graph source differs from review cohort")
    base = load(Path(plan["base"]))
    prior = [
        Path(plan["expansion"]) / "population.csv",
        Path(base["main"]) / "events.csv",
        Path(base["extra"]) / "population.csv",
        Path(base["hard"]["root"]) / "bodies.csv",
    ]
    for path in prior:
        if not set(pop.body).isdisjoint(scoring.table(path).body):
            raise ValueError(f"Reused a neuron from {path}")
    audit = []
    for name, run in runs.items():
        cfg = load(run / "config.json")
        if (
            cfg["graph"] != graph["graph"]
            or cfg["train"]["seeds"] != base["train"]["seeds"]
            or cfg["train"]["tie"] != base["train"]["tie"]
        ):
            raise ValueError("Incompatible graph, seeds or scoring settings")
        if (
            cfg["train"].get("initialize_from")
            and Path(cfg["train"]["initialize_from"]) not in runs.values()
        ):
            raise ValueError("Missing upstream checkpoint enrollment")
        audit.append(dict(arm_id=name, **check_enrollment(pop, events, run, cfg)))
    widths = scoring.table(root / "generation" / "summary.csv")[
        ["key", "mode", "body", "width_um", "kind"]
    ]
    events = events.merge(widths, on=["key", "mode", "body"], how="left", validate="one_to_one")
    if (
        events.width_um.isna().any()
        or len(events) != len(widths)
        or events.groupby("mode").width_um.nunique().ne(1).any()
        or events.duplicated(["body", "proposal", "mode"]).any()
        or events.groupby(["body", "proposal"])["mode"].nunique().ne(events["mode"].nunique()).any()
    ):
        raise ValueError("Missing or inconsistent fixed-width trials")
    return pop, events, graph["graph"], base, pd.DataFrame(audit)


def evaluation_record(event, start):
    """Same row convention as reconnect_eval.records for a single extra source."""
    rows = event["candidates"]
    ids = [i for i, r in enumerate(rows) if "slot" in r]
    valid = [rows[i] for i in ids]
    remap = {i: j for j, i in enumerate(ids)}
    neg = defaultdict(set)
    for i, j in event["rank"]:
        if rows[i]["y_edge"] != 1 or rows[j]["y_edge"] != 0:
            raise ValueError("Uncertified comparison")
        neg[rows[i]["target"]].add(remap[j])
    meta = {k: event[k] for k in ("key", "body", "group", "family", "mode", "proposal")}
    meta["arm"] = "scale"
    labels = np.array([r["y_edge"] for r in valid], int)
    centers = np.array([r["centers"] for r in valid], float).reshape(-1, 2, 3)
    gap = np.linalg.norm(centers[:, 1] - centers[:, 0], axis=-1)
    den = dict(
        total=len(rows),
        clouds=len(valid),
        refs=len(event["groups"]),
        unknown=sum(r["y_edge"] < 0 for r in rows),
        visible_unknown=int((labels < 0).sum()),
    )
    return meta, den, valid, np.array(ids), labels, gap, neg, start


def read_scale(root, table, graph):
    items, records, start = [], [], 0
    width = graph["same"] + graph["cross"]
    for body, rows in table.groupby("body"):
        path = root / "bodies" / body
        pc = np.load(path.with_suffix(".npy"), mmap_mode="r")
        if pc.shape != (rows.clouds.sum(), 3, 2, 512, 3) or pc.dtype != np.float32:
            raise ValueError("Unexpected point bank for " + body)
        with (
            path.with_suffix(".jsonl").open() as stream,
            np.load(root / "graph" / f"expansion_{body}.npz") as nb,
        ):
            for e, row in zip(map(json.loads, stream), rows.itertuples(), strict=True):
                if (
                    any(
                        e[k] != getattr(row, k)
                        for k in ("key", "body", "part", "group", "mode", "proposal", "family")
                    )
                    or len(e["groups"]) != row.references
                ):
                    raise ValueError("Review manifest mismatch")
                if not e["groups"]:
                    continue
                record = evaluation_record(e, start)
                records.append(record)
                count = record[1]["clouds"]
                if count != row.clouds:
                    raise ValueError("Proposal count mismatch")
                if count:
                    x, _ = event_arrays(e, pc)
                    neighbors = nb[row.key]
                    if (
                        neighbors.shape != (count * 2, width)
                        or neighbors.min() < -1
                        or neighbors.max() >= count * 2
                    ):
                        raise ValueError("Invalid within-event neighborhood")
                    items.append(Event(record[0], x, {}, neighbors))
                    start += count
    return items, records


def grade(records, predictions, spec, plan, base, events, root, out):
    distance, _ = scoring.references(records, None, 0.0)
    audit = scoring.table(root / "distance_audit.csv")
    check = distance.merge(audit, on=["key", "target"], validate="one_to_one")
    if (
        len(check) != len(audit)
        or len(distance) != len(check)
        or not check.positive.eq(check.pos_y).all()
    ):
        raise ValueError("Distance audit references differ")
    np.testing.assert_allclose(check.margin, -check.center_margin, atol=1.0e-10)
    tc = base["train"]
    frames, raw = [], []
    for label in spec["runs"]:
        rows = []
        if label == spec["reference"]:
            rows.append(distance.assign(method="distance", seed="mean"))
        scores = {str(seed): predictions[f"{label}_{seed}"].astype(float) for seed in tc["seeds"]}
        scores["mean"] = np.mean(list(scores.values()), axis=0)
        for seed, value in scores.items():
            refs, _ = scoring.references(records, value, tc["tie"])
            rows.append(refs.assign(method=spec.get("modes", {}).get(label, "context"), seed=seed))
        ref = scoring.comparison(pd.concat(rows, ignore_index=True), distance)
        raw.append(ref.assign(arm_id=label))
        folder = out / label / "evaluation"
        folder.mkdir(parents=True)
        ref.to_csv(folder / "references.csv", index=False)
        frames.append(
            report.review_rows(out / label, label, plan["site_rank"]["ambiguous_um"], tc["tie"])
        )
    pd.concat(raw, ignore_index=True).to_csv(out / "all_references.csv", index=False)
    df = pd.concat(frames, ignore_index=True)
    control = df[df.arm_id.eq(spec["reference"]) & df.method.eq("context") & df.seed.eq("mean")]
    paired = report.pair_with_control(df, control).merge(
        events[["key", "width_um", "kind"]], on="key", validate="many_to_one"
    )
    paired.to_csv(out / "paired.csv", index=False)
    keys = ["arm_id", "method", "seed"]
    for name, extra in [
        ("summary", []),
        ("by_body", ["body"]),
        ("by_width", ["mode", "width_um"]),
        ("by_stratum", ["level"]),
        ("by_cut", ["cut"]),
        ("by_width_stratum", ["mode", "level"]),
    ]:
        report.totals(paired, keys + extra).to_csv(out / f"{name}.csv")
    mean = paired[paired.seed.eq("mean")]
    intervals = []
    for (arm, method), data in mean.groupby(["arm_id", "method"]):
        for level, subset in [("all", data), *data.groupby("level")]:
            intervals.append(
                dict(
                    arm_id=arm,
                    method=method,
                    level=level,
                    **report.paired_interval(subset, base["hard"]),
                )
            )
    pd.DataFrame(intervals).to_csv(out / "paired_intervals.csv", index=False)
    print(report.totals(mean, keys[:2]).to_string(), flush=True)
