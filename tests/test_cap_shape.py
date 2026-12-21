import numpy as np
import pytest
from neuromend.cap_profiles import frame, ray_heights, coefficients
from neuromend.cap_geometry import parameters, polar_mask
from neuromend.cap_facets import ridge_mask


def defects(x, t, min_area):
    e = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    key = np.minimum(e[:, 0], e[:, 1]) * len(x) + np.maximum(e[:, 0], e[:, 1])
    _, ix, num = np.unique(key, return_inverse=True, return_counts=True)
    signed = np.bincount(ix, weights=np.sign(e[:, 0] - e[:, 1]))
    a, b, c = x[t].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    return np.array(
        [(num == 1).sum(), (num > 2).sum(), (signed != 0).sum(), (area < min_area).sum()]
    )


def test_ortho():
    for a in ([1.0, 1, 1], [1.0, 0, 0], [0.0, 0, 1], [0.0, 0, -1]):
        M = frame(a)
        assert np.allclose(M @ M.T, np.eye(3))
        assert np.isclose(np.linalg.det(M), 1.0)


def test_depth_first_hit_and_missing():
    v = np.array([[0, 0, 0.0], [1, 0, 1], [0, 1, 0]])
    x = np.vstack([v, v + [0, 0, 0.2]])
    f = np.array([[0, 1, 2], [3, 4, 5]])
    h = ray_heights(x, f, np.array([[0.1, 0.1], [0.2, 0.4], [1.0, 1.0]]), -0.1, 0.35)
    assert np.allclose(h[:2], [0.3, 0.2])
    assert np.isnan(h[2])


def test_harmonics():
    t = np.arange(24) * np.pi / 12
    z = 0.2 + 0.02 * np.cos(t) - 0.065 * np.sin(2 * t)
    y = coefficients(np.stack([z, z]), t)
    assert np.allclose(y[0, :5], [0.2, 0.02, 0.0, 0.0, -0.065], atol=0.002)
    z[:10] = np.nan
    assert np.isnan(coefficients([z], t)[0, 0])


def test_same_type_never_supplies_parameters():
    pool = [(str(i), i, i, 0.1, np.full((2, 12), float(i))) for i in range(5)]
    for j in range(20):
        r, meta = parameters(
            pool, "1", 0.1, dict(neighbors=4, core_blend=0.75), np.random.default_rng(j)
        )
        assert meta["ref_one"] != "1_1" and meta["ref_two"] != "1_1"
        assert meta["ref_one"] != meta["ref_two"]
        assert r.shape == (2, 12)


@pytest.mark.parametrize(
    "fn,variant",
    [(polar_mask, "polar"), (ridge_mask, "crest"), (ridge_mask, "contour"), (ridge_mask, "sector")],
)
def test_mask_is_closed_with_positive_volume(fn, variant):
    stats = np.tile(
        [0.20, 0.12, 0.08, 0.35, 0.76, 0.92, 0.05, 0.09, 0.07, 0.12, 0.03, 0.10], (2, 1)
    )
    for seed in range(24):
        rng = np.random.default_rng(seed)
        r = rng.uniform(0.055, 0.37)
        gap = rng.uniform(0.07, 0.31)
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        x, t, _ = fn(n, r, gap, stats, dict(pitch_um=[0.055, 0.095], variant=variant), rng)
        assert np.all(defects(x, t, 1.0e-15) == 0)
        a, b, c = x[t].transpose(1, 0, 2)
        assert (np.cross(a, b) * c).sum() > 0
        assert np.isclose((x @ n)[x @ n > 0].min(), gap / 2)
        assert np.isclose((x @ n)[x @ n < 0].max(), -gap / 2)
