"""Hemibrain transfer check with the fragment pair held fixed."""

import pandas as pd


def move_sites(edges, pick):
    """Return a copy of one neuron's tree with just the two chosen nodes replaced.

    Identify the original link by both fragment IDs and both node IDs.
    The stored tree and the scorer may use opposite endpoint orders.
    """
    if pick.frag_a == pick.frag_b:
        raise ValueError("Expected two different fragments")
    same = (
        (edges.frag_a == pick.frag_a)
        & (edges.frag_b == pick.frag_b)
        & (edges.node_a == pick.heal_a)
        & (edges.node_b == pick.heal_b)
    )
    reverse = (
        (edges.frag_a == pick.frag_b)
        & (edges.frag_b == pick.frag_a)
        & (edges.node_a == pick.heal_b)
        & (edges.node_b == pick.heal_a)
    )
    selected = same | reverse
    if selected.sum() != 1:
        raise ValueError("Expected exactly one original link")
    result = edges.copy()
    nodes = (pick.node_a, pick.node_b)
    result.loc[selected, ["node_a", "node_b"]] = nodes if same.any() else nodes[::-1]
    return result


def summarize(scores):
    """Paired counts per checkpoint and tolerance on all cases and the hard subset."""
    keys = ["arm", "head", "tol", "fold"]
    if scores.empty or scores.duplicated(keys + ["case_uid"]).any():
        raise ValueError("Expected one row per case and checkpoint at each tolerance")
    outcomes = {"right", "wrong", "both", "miss"}
    if not scores[["result", "heal_result"]].isin(outcomes).all().all():
        raise ValueError("Unknown scoring outcome")
    reference = scores.groupby(["case_uid", "tol"]).heal_result.nunique()
    if reference.gt(1).any():
        raise ValueError("Baseline changed across checkpoints")
    rows = []
    for key, group in scores.groupby(keys):
        for subset, cases in (("all", group), ("hard", group[group.stratum == "hard"])):
            baseline = cases.heal_result == "right"
            model = cases.result == "right"
            rows.append(
                dict(
                    zip(keys, key),
                    subset=subset,
                    n=len(cases),
                    heal=baseline.sum(),
                    model=model.sum(),
                    kept=(baseline & model).sum(),
                    broken=(baseline & ~model).sum(),
                    rescued=(~baseline & model).sum(),
                    both_wrong=(~baseline & ~model).sum(),
                    moved=cases.moved.sum(),
                    miss=(cases.result == "miss").sum(),
                )
            )
    return pd.DataFrame(rows)
