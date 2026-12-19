import pandas as pd
import pytest

from neuromend.edit_compare import compare_table


def evidence():
    # Both bodies reuse local piece IDs. Only body 1 has a mapped edit.
    rows = pd.DataFrame(
        dict(
            body=[1, 1, 1, 2, 2],
            number=[1, 2, 3, 1, 2],
            piece_a=[1, 1, 2, 1, 2],
            piece_b=[2, 2, 3, 2, 3],
        )
    )
    edits = pd.DataFrame(dict(body=[1, 1, 1], piece_a=[2, 3, 1], piece_b=[1, 1, 1]))
    checks = rows[["body", "number"]].assign(
        offset_um=[2.0, 2.1, None, None, None],
        strict_hops=[0, 0, 2, 1, None],
        strict_cc=[True, True, False, False, None],
        joint=[True, True, True, True, False],
        incomplete=False,
    )
    return rows, edits, checks


def test_repeated_swc_pair_and_incomplete_evidence():
    rows, edits, checks = evidence()
    result = compare_table(rows, edits, checks.iloc[::-1], site_um=2.0)
    assert result.comparison.tolist() == [
        "same_pair",
        "same_pair",
        "alternative",
        "unresolved",
        "unresolved",
    ]
    assert result.label.tolist() == [
        "edit_support",
        "site_review",
        "strong_conflict",
        "local_support",
        "unknown",
    ]
    assert result.at[2, "alternatives"] == [(1, 3)]


@pytest.mark.parametrize(
    "change",
    [
        {"strict_cc": None},
        {"strict_cc": True},
        {"strict_hops": 1},
        {"strict_hops": None},
        {"incomplete": True},
        {"joint": False},
    ],
)
def test_strong_requires_complete_strict_evidence(change):
    rows, edits, checks = evidence()
    result = compare_table(rows, edits, checks.assign(**change), site_um=2.0)
    assert result.at[2, "label"] == "possible_conflict"


def test_multiple_edits_do_not_imply_unique_replacement():
    rows, edits, checks = evidence()
    repeated = pd.concat([edits, edits.iloc[[1]]])
    assert compare_table(rows, repeated, checks, site_um=2.0).at[2, "label"] == "possible_conflict"


def test_mismatched_or_incomplete_rows_are_rejected():
    rows, edits, checks = evidence()
    with pytest.raises(ValueError, match="disagree"):
        compare_table(rows, edits, checks.iloc[1:], site_um=2.0)
    with pytest.raises(ValueError, match="offset"):
        compare_table(rows, edits, checks.assign(offset_um=None), site_um=2.0)
    with pytest.raises(ValueError):
        compare_table(rows, edits, pd.concat([checks, checks.iloc[:1]]), site_um=2.0)


def test_parallel_edits_and_uncertain_checks_stay_separate():
    rows, edits, checks = evidence()
    with pytest.raises(ValueError, match="flags"):
        compare_table(rows, edits, checks.assign(joint="False"), site_um=2.0)
    with pytest.raises(ValueError, match="distinct pieces"):
        compare_table(rows.assign(piece_b=rows.piece_a), edits, checks, site_um=2.0)
    result = compare_table(rows, edits.iloc[0:0], checks, site_um=2.0)
    assert result.comparison.eq("unresolved").all()
    assert result.at[2, "label"] == "unsupported"
    assert result.at[4, "label"] == "unknown"
