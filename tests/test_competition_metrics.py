import numpy as np
import pandas as pd
import pytest

from neuromend.competition_metrics import paired_interval, pair_with_control, review_rows, totals
from neuromend.reconnect_eval import references, comparison


def test_ambiguous_winner_does_not_become_a_negative(tmp_path):
    meta = dict(
        body="10",
        key="10_a",
        proposal=3,
        arm="expansion",
        family="competition",
        mode="wide",
        group="g",
    )
    records = [
        dict(
            y_edge=y,
            target=target,
            pieces=pair,
            centers=np.zeros((2, 3)),
            points_um=np.zeros((2, 3)),
            label=label,
        )
        for y, target, pair, label in [
            (1, 0, [0, 1], "pos"),
            (0, 0, [1, 0], "wrong_site"),
            (-1, 0, [0, 1], "unknown"),
            (0, -1, [0, 2], "skip_middle"),
        ]
    ]
    data = [
        (
            meta,
            dict(refs=1),
            records,
            np.arange(4),
            np.array([1, 0, -1, 0]),
            np.array([0.7, 0.2, 0.3, 0.1]),
            {0: {1, 3}},
            0,
        )
    ]
    scores = np.zeros((4, 7))
    scores[:, 0] = [1.0, 0.0, 2.0, 3.0]
    ref, _ = references(data, scores, 1.0e-6)
    dist, _ = references(data, None, 0.0)
    assert ref.at[0, "result"] == "wrong" and ref.at[0, "wrong_site"] == "right"
    assert ref.at[0, "pair_top"] == "unknown" and ref.at[0, "first_positive"] == 2
    assert ref.at[0, "verified_rank"] == 1 and ref.at[0, "delta_um"] == pytest.approx(-0.5)
    test = comparison(ref.assign(method="context", seed="mean"), dist)
    assert len(test) == 1 and test.local.isna().all()
    (tmp_path / "evaluation").mkdir()
    test.to_csv(tmp_path / "evaluation/references.csv", index=False)
    first = review_rows(tmp_path, "top1", 0.1, 1.0e-6)
    assert first.level.tolist() == ["hard"] and first.full_unknown.all()
    all_rows = pair_with_control(first, first.assign(correct_site=False))
    table = totals(all_rows, ["arm_id", "method"])
    assert table.gain.sum() == 1 and table.cut_accuracy.iloc[0] == 1.0
    with pytest.raises(ValueError, match="references"):
        pair_with_control(first, first.assign(pair_size=4))


def test_intervals_resample_whole_types():
    frame = pd.DataFrame(
        dict(
            correct_site=[True, True, False],
            previous=[False, False, True],
            group=["g1", "g1", "g2"],
        )
    )
    ans = paired_interval(frame, dict(bootstrap=100, stream_seed=5))
    assert ans == dict(types=2, refs=3, delta=1 / 3, low=-1.0, high=1.0)
