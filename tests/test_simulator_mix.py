"""Hand-check the units of observation, proposal and usable-sample counts."""

import numpy as np
import pandas as pd
import pytest

from neuromend import mix_recipe as mix
from neuromend.mix_survey import overlap, shares
from neuromend.simulator_mix import budgets


def test_overlap_uses_both_ends_and_maximum_cardinality():
    # The closest pair (0,2) would block two valid matches. Slab endpoints are reversed.
    frame = pd.DataFrame(
        [
            (1, 0, "local", 8, 9, 0, 0.1),
            (1, 1, "local", 8, 9, 0.22, 0.32),
            (1, 2, "slab", 9, 8, 0.11, 0.01),
            (1, 3, "slab", 9, 8, -0.10, -0.20),
            (2, 0, "local", 8, 9, 0, 0.1),
            (2, 1, "slab", 8, 9, 0, 0.45),
            (2, 2, "slab", 8, 7, 0, 0.1),
        ],
        columns=["body", "index_in_body", "kind", "pa", "pb", "xa", "xb"],
    )
    matches = overlap(frame.assign(ya=0, za=0, yb=0, zb=0), 0.3)
    assert set(zip(matches.local_id, matches.slab_id)) == {(0, 3), (1, 2)}
    assert set(matches.body) == {1}
    assert len(overlap(frame.assign(ya=0, za=0, yb=0, zb=0), 0.15)) == 1


def test_body_votes_and_quotas():
    frame = pd.DataFrame(dict(local=[0, 1, 1], shared=[0, 1, 0], sites=[0, 1, 4]))
    assert shares(frame) == {"slab_first": 0.125, "split_shared": 0.375, "local_first": 0.625}
    # Half the usable items should be local. The other arm has four times the yield.
    assert mix.quotas(0.5, 0.1, 0.4) == pytest.approx(0.8)
    df = budgets({}, dict(local=0.1, slab=0.4), dict(hard_fractions=[0.2], usable_budget=100))
    assert df[["local", "slab", "hard"]].values.tolist() == [[40, 40, 20]]
    with pytest.raises(ValueError):
        mix.quotas(0.5, 0, 0.4)


def example():
    # One local hit out of four narrow plans versus four out of four wide plans.
    t = pd.DataFrame(
        dict(
            body=["a"] * 8,
            group=["A"] * 8,
            kind="local",
            part="fit",
            proposal=range(8),
            attempt=range(8),
            extension=0,
            mode="oblique",
            width=[0.08] * 4 + [0.2] * 4,
            gap=[0.08] * 4 + [0.2] * 4,
            D=0.15,
            minor=0.96,
            tail_count=0,
            reason=["miss"] * 3 + ["ok"] * 5,
        )
    )
    r = t.iloc[[3, 5]]
    return r, t


def test_yield_correction_includes_failures_and_is_order_independent():
    real, trials = example()
    spec = mix.fit(real, trials, "local", {"width": [0.1]}, 8, 1e-6)
    p = mix.probabilities(trials, spec)
    assert p.sum() == pytest.approx(1)
    assert p[:4].sum() == pytest.approx(0.8, abs=0.001)
    assert np.allclose(
        p, mix.probabilities(trials.drop(columns=["reason", "gap", "minor", "D"]), spec)
    )
    t = trials.sample(frac=1, random_state=9)
    assert np.allclose(mix.weights_for(t, spec), p[t.index])
    before, after = [
        mix.compare(real, trials, "local", v, dict(high_cos=0.95), []) for v in [np.ones(8) / 8, p]
    ]
    assert before["yield_rate"] == pytest.approx(0.625)
    assert after["yield_rate"] == pytest.approx(0.4, abs=0.001)
    assert after["gap"] < 0.001 and before["gap"] == pytest.approx(0.3)
    assert after["hits"] == 5 and after["hit_ess"] < 5


def test_no_outcome_or_review_in_fit():
    r, t = example()
    with pytest.raises(ValueError, match="pre-cut"):
        mix.fit(r, t, "local", {"gap": [0.1]}, 8, 0.003)
    with pytest.raises(ValueError, match="Fit only"):
        mix.fit(r, t.assign(part="review"), "local", {"width": [0.1]}, 8, 0.003)
    with pytest.raises(ValueError, match="Incomplete"):
        mix.fit(r, t.iloc[:-1], "local", {"width": [0.1]}, 8, 0.003)


def test_type_resampling_couples_arms():
    r, t = example()
    arms = [(t, np.ones(len(t)))] * 2
    gain = mix.paired_gain(r, arms, "local", dict(bootstrap=100, seed=7))
    assert gain["low"] == gain["high"] == 0
    assert gain["valid"] == 100


def test_eligible_mass_counts_an_event_once():
    events = pd.DataFrame(
        dict(body="a", kind=["local", "local", "slab", "hard"], attempt=[0, 1, 0, 0], part="fit")
    )
    assert np.allclose(mix.sampling_mass(events, 0.6, 0.2), [0.24, 0.24, 0.32, 0.2])
    with pytest.raises(ValueError, match="Missing"):
        mix.sampling_mass(events.iloc[:-1], 0.6, 0.2)
    for bad in [pd.concat([events, events]), events.assign(part="review")]:
        with pytest.raises(ValueError, match="fit"):
            mix.sampling_mass(bad, 0.6, 0.2)
