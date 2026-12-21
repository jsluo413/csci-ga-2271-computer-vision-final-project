"""Test conditional allocation, observable rates, type disjointness and recipe export."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

from neuromend.corruption_fit import calibrate, discrepancies, fit, measure, predictions
from neuromend.corruption_recipe import draw, recipe


def test_selection_bias():
    # Equal intended trial frequencies, but only 1/4 of the second cell survives.
    rates = np.array([[1.0, 0.0, 1.0], [0.0, 0.25, 0.25]])
    uniform, yield0 = predictions(np.zeros(3), rates, 2)
    assert np.allclose(uniform, [0.8, 0.2]) and np.isclose(yield0, 0.625)
    target = np.array([0.5, 0.5])
    z = fit(target, rates, 2, 1, penalty=1.0e-6)
    assert softmax(z[:2])[1] == pytest.approx(0.8, abs=0.002)
    assert np.allclose(predictions(z, rates, 2)[0], target, atol=0.002)


def test_equal_votes():
    # A cell with two measured pairs receives the same real mass as a cell with one.
    real = pd.DataFrame(
        {
            "body": [1, 1, 2],
            "group": ["x", "x", "y"],
            "gap": [0.05, 0.05, 0.2],
            "D": [0.1, 0.1, 0.32],
            "tail_count": [1, 1, 2],
            "minor": [0.9, 0.9, 0.98],
        }
    )
    trials = pd.DataFrame(
        {"body": [3, 4], "group": ["z", "w"], "mode": ["normal"] * 2, "width": [0.12, 0.12]}
    )
    observed = real.iloc[:2].assign(body=3, group="z", mode="normal", width=0.12)
    _w, _m, b, groups, resample = measure("local", real, trials, observed)
    target, rates = resample(np.ones(len(groups)))
    assert np.allclose(target[:4], [0.5, 0.0, 0.5, 0.0])
    assert np.isclose(rates[0, -1], 0.5)
    assert discrepancies(target, target, b)["mean_tv"] == 0.0


def test_recipe():
    w = pd.DataFrame(
        [
            ("local", "width_um", 0.12, 1.0),
            ("local", "mode", "normal", 1.0),
            ("slab", "width_um", 0.08, 1.0),
            ("slab", "shift_um", 0.04, 1.0),
        ],
        columns=["kind", "parameter", "value", "probability"],
    )
    r = recipe(w)
    rng = np.random.default_rng(0)
    assert draw(r, "local", rng)["mode"] == "normal"
    s = draw(r, "slab", rng)
    assert np.isclose(np.hypot(s["delta_x_um"], s["delta_y_um"]), 0.04)
    with pytest.raises(ValueError):
        draw(r, "mixed", rng)
    with pytest.raises(ValueError):
        recipe(w.assign(probability=0.5))


def saved_inputs():
    path = Path(__file__).resolve().parents[1] / "data/calibration.json"
    return json.loads(path.read_text())


def test_refit_reproduces_both_review_groups():
    table, settings = calibrate(saved_inputs())
    np.testing.assert_allclose(
        table.uniform, [0.303, 0.379, 0.354, 0.291, 0.515, 0.389], atol=5.1e-4
    )
    np.testing.assert_allclose(
        table.fitted, [0.174, 0.335, 0.266, 0.195, 0.461, 0.343], atol=5.1e-4
    )
    assert set(settings["families"]) == {"local", "slab"}


def test_review_observations_cannot_change_fitted_weights():
    data = saved_inputs()
    _, expected = calibrate(data)
    data["local"]["sets"]["review"] = data["local"]["sets"]["extra"]
    _, actual = calibrate(data)
    assert expected == actual


def test_corrupt_histogram_rejected():
    data = saved_inputs()
    data["local"]["sets"]["fit"]["rates"][0][0] += 1
    with pytest.raises(ValueError, match="Histogram"):
        calibrate(data)
