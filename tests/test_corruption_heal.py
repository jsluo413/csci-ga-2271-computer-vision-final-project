"""Checks for the boundary between reconstruction, placement and topology."""

import json

import numpy as np
import pandas as pd
import pytest

from neuromend.corruption_heal_eval import assess, cable_graph, chain_info, evaluate, ordered

CFG = {"map_limit_um": 1.0, "cable_um": 1.0, "window_um": 0.35}


def scene():
    # Node 2 lies close to 0 in space, but is over 4 um away along the cable.
    xyz = np.array(
        [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.1, 0.0, 0.0], [0.4, 0.0, 0.0], [2.0, 0.0, 0.0]]
    )
    d = {
        "xyz": xyz,
        "ids": np.arange(1, 6),
        "piece": np.array([0, 0, 0, 1, 2]),
        "comp": np.array([2, 2, 2, 1, 0]),
        "sizes": [100, 60, 300],
    }
    g = {"id": 0, "pieces": [0, 1], "points_um": xyz[[0, 3]]}
    return d, g, cable_graph(xyz, np.array([[0, 1], [1, 2]]))


def test_swap():
    d, g, a = scene()
    r = assess(g, d, [(3, 0)], a, CFG)
    assert r["site"] and r["exact"] and r["chosen_a"] == 1 and r["chosen_b"] == 4


def test_fold():
    d, g, a = scene()
    r = assess(g, d, [(3, 2)], a, CFG)
    assert r["status"] == "wrong_site" and r["window"] and r["max_cable_um"] > 4


def test_unobservable():
    d, g, a = scene()
    d["piece"][3] = 2
    assert assess(g, d, [], a, CFG)["status"] == "no_skeleton"


def test_distant_reference():
    d, g, a = scene()
    g["points_um"][0, 2] = 1.2
    assert assess(g, d, [(3, 0)], a, CFG)["status"] == "far_reference"


def test_split_piece():
    d, g, a = scene()
    d["comp"][2] = 3
    assert assess(g, d, [(0, 3)], a, CFG)["status"] == "split_skeleton"


def test_chain():
    d, g, a = scene()
    link = [(3, 4), (4, 0)]
    assert assess(g, d, link, a, CFG)["status"] == "missing_pair"
    h = {"pieces": [2, 1]}
    assert chain_info(g, h, d, link)["bypass"]
    assert ordered(link, d["piece"], [0, 2]) == [(0, 4)]
    d["piece"][3] = 2
    assert not chain_info(g, h, d, [(4, 0)])["bypass"]


def fixture_event(root, key, hard=False):
    d, g, _ = scene()
    d["sizes"] = np.array(d["sizes"])
    d["edges"] = np.array([[0, 1], [1, 2]], int)
    d["comp"] = np.array([0, 0, 0, 1, 2])
    (root / "predictions").mkdir(exist_ok=True)
    (root / "reference").mkdir(exist_ok=True)
    np.savez(root / "predictions" / f"{key}.npz", **d)
    np.save(root / "predictions" / f"{key}.added.npy", [[2 if hard else 0, 3], [3, 4]])
    ref = {
        "key": key,
        "body": 1,
        "vertices": d["sizes"].tolist(),
        "groups": [
            {"reason": "usable", "pieces": [0, 1], "points_um": g["points_um"].tolist(), "id": 0}
        ],
        "audit": {"group_ids": [0], "rival_pieces": [0, 2], "exact_split": True},
    }
    (root / "reference" / f"{key}.json").write_text(json.dumps(ref))
    return {
        "batch": "example",
        "key": key,
        "body": 1,
        "mode": "wide" if hard else "narrow",
        "site": 0,
        "hard": hard,
        "reversal": False,
        "control": "control",
        "available": True,
    }


@pytest.mark.parametrize("include_hard", [False, True])
def test_export_control_and_single_cut(tmp_path, include_hard):
    records = [fixture_event(tmp_path, "control")]
    if include_hard:
        records.append(fixture_event(tmp_path, "wide", True))
    pd.DataFrame(records).to_csv(tmp_path / "events.csv", index=False)
    result = tmp_path / "tables"
    summary = evaluate(tmp_path, dict(CFG, inputs={"example": tmp_path}), result)
    assert summary["usable"].sum() == 1 + include_hard
    pairs = pd.read_csv(result / "paired.csv")
    assert len(pairs) == int(include_hard)
    assert pairs.bypass.isna().all()
    assert pd.read_csv(result / "chains.csv").empty
    if include_hard:
        assert pairs.status.tolist() == ["wrong_site"]
        assert pairs.control_status.tolist() == ["within_tolerance"]


def test_missing_control_still_fails(tmp_path):
    pd.DataFrame([fixture_event(tmp_path, "wide", True)]).to_csv(
        tmp_path / "events.csv", index=False
    )
    with pytest.raises(ValueError, match="Missing narrow control"):
        evaluate(tmp_path, dict(CFG, inputs={"example": tmp_path}))
