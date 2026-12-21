import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from neuromend.surface_audit import scores, weights, bootstrap, common
from neuromend.surface_bank import area_sample, clouds
from neuromend.surface_features import describe
from neuromend.surface_center import refine


def test_area_and_subdivision():
    v = np.array(
        [[0.0, 0.0, 0.0], [2, 0, 0], [0, 2, 0], [3, 0, 0], [4, 0, 0], [3, 1, 0], [3.25, 0.25, 0]]
    )
    f = np.array([[0, 1, 2], [3, 4, 6], [4, 5, 6], [5, 3, 6]])
    p = area_sample(v, f, np.zeros(3), 5, 15000, np.random.default_rng(10))
    # The smaller triangle contributes 20% of area despite having three faces.
    assert np.mean(p[:, 0] > 2) == pytest.approx(0.2, abs=0.016)
    assert np.allclose(np.mean(p[p[:, 0] < 2], axis=0), [2 / 3, 2 / 3, 0], atol=0.015)


def test_crop_with_all_vertices_outside():
    v = np.array([[-5.0, -5.0, 0.0], [5, -5, 0], [0, 6, 0]])
    f = np.array([[0, 1, 2]])
    p = area_sample(v, f, np.zeros(3), 1.5, 1000, np.random.default_rng(10))
    assert np.max(np.linalg.norm(p, axis=1)) <= 1.5
    assert np.mean(np.sum(p * p, axis=1)) == pytest.approx(1.125, abs=0.09)


def test_cloud_translation():
    a = np.array([[-0.2, -0.2, 0.0], [0.2, -0.2, 0], [0, 0.2, 0]])
    f = np.array([[0, 1, 2]])
    opt = dict(points_per_side=128, radius_um=0.5, repeats=2)

    def get(delta):
        return clouds(
            [(a + delta, f), (a + [0, 0, 0.2] + delta, f)],
            np.array([[0, 0, 0], [0, 0, 0.2]]) + delta,
            opt,
            np.random.default_rng(12),
        )

    assert np.allclose(get(0), get(600), atol=1e-6)


def test_unordered_points():
    rng = np.random.default_rng(25)
    q = rng.normal(size=(2, 256, 3)) * 0.13
    q[1, :, 2] += 0.5
    a = describe(q)
    b = describe(q[::-1, ::-1])
    assert np.allclose(list(a.values()), list(b.values()))


def test_weight_per_body_and_site():
    t = pd.DataFrame(
        dict(
            scheme=["real"] * 3 + ["prior"] * 4,
            body=[1, 1, 2, 1, 1, 1, 2],
            slot=[0, 1, 0, 0, 1, 2, 0],
            proposal=[None, None, None, 3, 3, 8, 6],
        )
    )
    w = weights(t)
    assert np.allclose([w[:2].sum(), w[2], w[3:6].sum(), w[-1]], len(t) / 4)
    assert np.isclose(w[3] + w[4], w[5])
    assert len(common(t, ["prior"])) == 7
    assert not len(common(t, ["missing"]))


def test_group_bootstrap_ties():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.2, 0.5])
    v = bootstrap(y, p, np.ones(4), ["x"] * 4, seed=4, reps=12)
    assert np.allclose(v, roc_auc_score(y, p))


def test_reject_leakage():
    d = pd.DataFrame(dict(body=[1], group=["t"]))
    with pytest.raises(ValueError, match="leakage"):
        scores(d, d, ["body"], "linear", seed=4)
    with pytest.raises(ValueError, match="shared"):
        scores(d, d, ["pc_gap"], "trees", seed=4)


def test_refine_draws_from_the_visible_faces():
    a = np.array([[-0.2, -0.2, 0.0], [0.2, -0.2, 0], [0, 0.2, 0]])
    f = np.array([[0, 1, 2]])
    anchors = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]])
    q = refine([(a, f), (a + anchors[1], f)], anchors, np.random.default_rng(42))
    np.testing.assert_allclose(q[:, 2], anchors[:, 2], atol=1e-6)
