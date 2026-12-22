import json
import numpy as np
import pandas as pd
import pytest

from neuromend.transfer_score import match_radius, choose
from neuromend.transfer_score import spread
from neuromend.transfer_score import paired, parse_answers, pick


def test_same_mesh_pair_in_either_order():
    v = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 0, 0.1], [1, 0, 0.1]])
    lab = np.array([3, 7, 3, 7])
    a = np.array([0, 1])
    assert match_radius(v, lab, np.array([[3, 2]]), a) == pytest.approx(0.1)
    lab[3] = 4
    assert np.isinf(match_radius(v, lab, np.array([[3, 2]]), a))


def test_single_truth_and_non_decisions():
    data = pd.DataFrame(
        dict(
            body=["1"] * 7,
            truth=["X", "Y", "X", "both", "pending", "uncertain", "required"],
            distance=["Y", "Y", "X", "Y", "X", "Y", "Y"],
            local=["X", "X", "tie", "X", "X", "Y", "Y"],
        )
    )
    a = paired(data, ["local"]).iloc[0]
    assert (a.single, a.decidable, a.acceptable) == (3, 4, 2)
    assert (a.right, a.wrong, a.ties, a.rescued, a.broke) == (1, 1, 1, 1, 1)
    assert pick(np.array([0.01, -0.1, 0]), 1e-6).tolist() == ["X", "Y", "tie"]


def test_review_labels_bound_to_one_manifest(tmp_path):
    p = tmp_path / "answers.json"
    a = dict(id="R003", choice="Y")

    def write(answers):
        p.write_text(json.dumps(dict(review="v", answers=answers)))

    write([a])
    assert parse_answers(p, {"R001", "R003"}, "v") == {"R003": "Y"}
    with pytest.raises(ValueError):
        parse_answers(p, {"R003"}, "other")
    for bad in [[a, a], [dict(id="unknown", choice="X")], [dict(id="R003", choice="bad")]]:
        write(bad)
        with pytest.raises(ValueError):
            parse_answers(p, {"R003"}, "v")


def test_priority_and_thinning():
    sites = pd.DataFrame([dict(key="a", case=1, body="12", group="t")])
    others = pd.DataFrame(
        dict(
            key=["a"] * 3,
            third=[False, True, True],
            rival_gap=[0.1, 0.5, 0.4],
            rival=[2, 3, 4],
            closer=[True, False, False],
        )
    )
    result = choose(sites, others, "third").iloc[0]
    assert result.rival == 4 and result.arm == "third" and not result.closer
    a = np.array([[[1.0, 2, 3], [0, 1, 2]]])
    assert spread(np.concatenate([a, a + 0.1, a + 10]), [], 0.5, 2) == [0, 2]


def test_scored_alternatives():
    scores = paired(pd.read_csv("data/alternatives.csv"), ["distance", "local", "context"])
    assert scores.single.tolist() == [31, 31, 31]
    assert scores.right.tolist() == [28, 29, 30]
    assert scores.both.eq(17).all()
    assert scores.cases.eq(60).all()
