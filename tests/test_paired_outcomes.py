import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from neuromend.displacement import matched_config, recount
from neuromend.competition_writeback import ensemble, file_hash


def load():
    return pd.read_csv("data/paired.csv", dtype={"seed": str}), matched_config("dtop")["hard"]


def test_same_loss_fixes_and_breaks():
    rows, settings = load()
    totals, changes = recount(rows, settings)
    assert totals.loc["local"].tolist() == [61, 22, 39, 60, 43, 131, 126]
    assert totals.loc["dtop"].tolist() == [43, 8, 35, 42, 41, 101, 99]
    assert pd.isna(totals.at["nsk_distance", "rank / 146"])
    hb = changes.loc[changes.cohort.eq("hb1.0")].set_index("model")
    assert hb.fixed.tolist() == [19, 1, 20]
    assert hb.broke.tolist() == [1, 1, 0]
    assert hb.loc["local", ["improved", "declined"]].tolist() == [18, 1]
    np.testing.assert_allclose(
        hb.loc["local", ["low", "high"]].astype(float), [0.15277778, 0.38358799], atol=1e-7
    )
    assert changes[changes.cohort.eq("writeback")].types.eq(14).all()


def test_seeds_and_undefined_outcomes():
    rows, settings = load()
    results = [recount(rows, settings, seed)[0]["hb1.0 / 68"] for seed in (701, 702, 703)]
    assert [r["local"] - r["dtop"] for r in results] == [19, 17, 20]
    assert [r["top1"] - r["geometry"] for r in results] == [-1, 2, -3]
    with pytest.raises(ValueError, match="binary"):
        recount(rows.assign(local=-1), settings)
    with pytest.raises(ValueError, match="ranking"):
        recount(rows.fillna({"nsk_distance": 0}), settings)


def test_repeat_outputs_and_input_lock(tmp_path):
    seeds = matched_config("dtop")["train"]["seeds"]
    config = {"runs": ["dtop"], "seeds": seeds, "write_seeds": True}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "review.csv").write_text("size\n1\n")
    arrays = {f"dtop_{s}": np.full((1, 7), float(i)) for i, s in enumerate(seeds)}
    np.savez(tmp_path / "predictions.npz", **arrays)
    files = ["config.json", "review.csv", "predictions.npz"]
    lock = {"sha256": {name: file_hash(tmp_path / name) for name in files}}
    (tmp_path / "locked.json").write_text(json.dumps(lock))
    _, _, values = ensemble(tmp_path)
    np.testing.assert_allclose(values["dtop"], np.mean(list(arrays.values()), axis=0))
    for key, value in arrays.items():
        np.testing.assert_array_equal(values[key], value)
    (tmp_path / "review.csv").write_text("size\n2\n")
    with pytest.raises(ValueError, match="Changed"):
        ensemble(tmp_path)
