import numpy as np
import pandas as pd


def read(path):
    return pd.read_csv(path, dtype={"body": str, "seed": str})


def review_rows(root, label, cutoff, tie):
    ref = read(root / "evaluation/references.csv")
    ref = ref[ref.wrong_site.notna()].copy()
    ref["arm_id"] = label
    ref["level"] = np.select(
        [ref.delta_um < -tie, ref.delta_um <= cutoff], ["hard", "ambiguous"], default="easy"
    )
    ref["bank"] = np.where(ref.family.eq("competition"), "competition", "patch")
    ref["cut"] = ref.body + "_" + ref.bank + "_" + ref.proposal.astype(str)
    ref["correct_site"] = ref.wrong_site.eq("right")
    ref["tie_site"] = ref.wrong_site.eq("tie")
    ref["nearer_error"] = ref.level.eq("hard")
    ref["nearer_positive"] = ref.delta_um.gt(tie)
    ref["full_positive"] = ref.pair_top.eq("pos")
    ref["full_negative"] = ref.pair_top.eq("wrong_site")
    ref["full_unknown"] = ref.pair_top.eq("unknown")
    ref["full_tie"] = ref.pair_top.eq("tie")
    categories = ref[["full_positive", "full_negative", "full_unknown", "full_tie"]]
    if not categories.sum(axis=1).eq(1).all():
        raise ValueError("Invalid site winners")
    if (ref.full_positive & ~ref.correct_site).any() or (
        ref.full_negative & ref.correct_site
    ).any():
        raise ValueError("Disagreement between verified and open winners")
    return ref


def pair_with_control(frame, base):
    """Pair on the exact same review reference and candidate geometry."""
    keys = ["key", "target", "body", "group", "arm", "mode", "cut", "level"]
    ref = base[keys + ["correct_site", "delta_um", "pair_size"]].rename(
        columns={"correct_site": "previous", "delta_um": "old_gap", "pair_size": "old_count"}
    )
    paired = frame.merge(ref, on=keys, how="left", validate="many_to_one")
    if (
        paired.previous.isna().any()
        or not paired.pair_size.eq(paired.old_count).all()
        or not np.allclose(paired.delta_um, paired.old_gap, rtol=0, atol=1e-12)
        or paired.duplicated(["arm_id", "method", "seed", "key", "target"]).any()
        or not paired.groupby(["arm_id", "method", "seed"]).size().eq(len(base)).all()
    ):
        raise ValueError("Review references or candidates differ")
    paired["gain"] = paired.correct_site & ~paired.previous
    paired["loss"] = ~paired.correct_site & paired.previous
    paired["rescued_distance"] = paired.correct_site & paired.nearer_error
    paired["broke_distance"] = ~paired.correct_site & paired.nearer_positive
    return paired


def totals(df, keys):
    outcomes = [
        "correct_site",
        "tie_site",
        "nearer_error",
        "rescued_distance",
        "broke_distance",
        "previous",
        "gain",
        "loss",
        "full_positive",
        "full_negative",
        "full_unknown",
        "full_tie",
    ]
    stats = df.groupby(keys)
    table = (
        stats[outcomes]
        .sum()
        .join(
            stats.agg(
                refs=("key", "size"),
                bodies=("body", "nunique"),
                types=("group", "nunique"),
                cuts=("cut", "nunique"),
                mean_um=("site_um", "mean"),
                mean_max_um=("max_site_um", "mean"),
                worst_rank=("verified_rank", "max"),
                worst_full_rank=("first_positive", "max"),
            )
        )
    )
    table["net_vs_previous"] = table.gain - table.loss
    table["cut_accuracy"] = (
        df.groupby(keys + ["cut"]).correct_site.mean().groupby(level=keys).mean()
    )
    return table


def paired_interval(df, settings):
    """Paired change in hit rate, keeping correlated neurons and cut variants together."""
    counts = df.assign(diff=df.correct_site.astype(int) - df.previous.astype(int)).groupby("group")
    arr = counts["diff"].agg(["size", "sum"]).to_numpy()
    rng = np.random.default_rng(settings["stream_seed"])
    ids = rng.integers(len(arr), size=(settings["bootstrap"], len(arr)))
    n, net = arr[ids].sum(axis=1).T
    lo, hi = np.quantile(net / n, [0.025, 0.975])
    return dict(
        types=len(arr),
        refs=int(arr[:, 0].sum()),
        delta=arr[:, 1].sum() / arr[:, 0].sum(),
        low=lo,
        high=hi,
    )
