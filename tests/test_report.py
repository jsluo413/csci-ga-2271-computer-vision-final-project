from pathlib import Path

import pytest

from neuromend.report import coverage, read_table, summarize

DATA = Path(__file__).resolve().parents[1] / "data"


def test_folds_reproduce_all_three_comparisons():
    rows = read_table(DATA / "flywire_folds.csv")
    assert len(rows) == 1088
    total, pair, heal, table = summarize(rows)
    assert (total, pair, heal) == (3244, 3170, 2862)
    assert table == {"S1": (2859, 13, 16, -3), "S1r": (2869, 33, 26, 7), "joint": (2867, 28, 23, 5)}


def test_reject_cross_fold_groups_and_impossible_transitions():
    rows = read_table(DATA / "flywire_folds.csv")
    bad = dict(rows[0], fold="3")
    with pytest.raises(ValueError, match="multiple folds"):
        summarize([*rows, bad])
    rows[1]["S1_broke"] = "10000"
    with pytest.raises(ValueError, match="inconsistent"):
        summarize(rows)


def test_coverage_is_a_separate_sample():
    rows = read_table(DATA / "candidate_errors.csv")
    assert len(rows) == 502
    assert len({r["neuron"] for r in rows}) == 150
    assert coverage(rows) == [482, 496]
    assert coverage(rows, 0.5) == [442, 479]
    rows[0]["all_nodes_um"] = "1000"
    with pytest.raises(ValueError, match="errors"):
        coverage(rows)
