"""Separate direct edit support, candidate replacements and missing evidence."""

from collections import Counter, defaultdict
from math import isfinite

import pandas as pd

from .edit_audit import candidate_swaps


def classify(row, matched, alternatives, site_um):
    """Apply the review rules to one aligned observation."""
    if matched:
        if pd.isna(row.offset_um) or not isfinite(row.offset_um) or row.offset_um < 0:
            raise ValueError("Missing endpoint offset for a mapped edit")
        return "site_review" if row.offset_um > site_um else "edit_support"

    measured = pd.notna(row.strict_hops)
    connected = row.joint and pd.notna(row.strict_cc) and row.strict_cc
    support = measured and (row.strict_hops <= 1 or connected)
    if alternatives:
        # One active edit and one removable crossing on its path.
        unique = len(alternatives) == 1 and alternatives[0][1]
        disconnected = row.joint and pd.notna(row.strict_cc) and not row.strict_cc
        if unique and measured and disconnected and not support and not row.incomplete:
            return "strong_conflict"
        return "possible_conflict"
    if support:
        return "local_support"
    if not measured or not row.joint or row.incomplete:
        return "unknown"
    return "unsupported"


def compare_table(crossings, edits, checks, *, site_um):
    """Join one observation per crossing and classify every SWC edge separately.

    Crossings have body, number and piece_a/piece_b. Edits have one row per
    active mapped edge with body and piece_a/piece_b. Checks are keyed by
    body and number. See docs/experiments.md for the evidence fields.
    """
    keys = ["body", "number"]
    observations = ["offset_um", "strict_hops", "strict_cc", "joint", "incomplete"]
    if not isfinite(site_um) or site_um < 0:
        raise ValueError("Expected a nonnegative site tolerance")
    if crossings[keys + ["piece_a", "piece_b"]].isna().any().any():
        raise ValueError("Missing SWC crossing or piece ID")
    if edits[["body", "piece_a", "piece_b"]].isna().any().any():
        raise ValueError("Expected only mapped edit pairs")
    if (
        not checks[["joint", "incomplete"]].isin([True, False]).all().all()
        or not checks.strict_cc.dropna().isin([True, False]).all()
    ):
        raise ValueError("Invalid review flags")
    rows = crossings[keys + ["piece_a", "piece_b"]].merge(
        checks[keys + observations], on=keys, how="inner", validate="one_to_one"
    )
    if len(rows) != len(crossings) or len(rows) != len(checks):
        raise ValueError("Crossings and checks disagree")

    if (rows.piece_a == rows.piece_b).any():
        raise ValueError("SWC crossing must join distinct pieces")
    mapped = defaultdict(Counter)
    for r in edits.itertuples():
        if r.piece_a != r.piece_b:
            mapped[r.body][tuple(sorted((r.piece_a, r.piece_b)))] += 1

    result = []
    for body, group in rows.groupby("body", sort=False):
        pairs = mapped[body]
        swaps = defaultdict(list)
        for pair, numbers in candidate_swaps(group.itertuples(), pairs):
            unique_swap = len(numbers) == 1 and pairs[pair] == 1
            for number in numbers:
                swaps[number].append((pair, unique_swap))
        for r in group.itertuples():
            pair = tuple(sorted((r.piece_a, r.piece_b)))
            matched = pair in pairs
            alternatives = swaps[r.number]
            category = "same_pair" if matched else "alternative" if alternatives else "unresolved"
            result.append(
                dict(
                    body=body,
                    number=r.number,
                    pair=pair,
                    comparison=category,
                    label=classify(r, matched, alternatives, site_um),
                    alternatives=[alt for alt, _ in alternatives],
                )
            )
    return pd.DataFrame(result, columns=[*keys, "pair", "comparison", "label", "alternatives"])
