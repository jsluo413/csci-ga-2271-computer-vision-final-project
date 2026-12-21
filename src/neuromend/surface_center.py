import numpy as np
from scipy.spatial import cKDTree
from .surface_bank import area_sample


def refine(patches, anchors, rng):
    """Robust centroids of the nearest opposing surface band. Measure once from independent pilot points."""
    draws = [area_sample(x, t, p, 0.34, 2048, rng) for (x, t), p in zip(patches, anchors)]

    def center(a, b, p):
        dist = cKDTree(b).query(a)[0]
        # Integrate over a band of surface of comparable depth on both sides.
        w = np.exp(-(dist - dist.min()) / 0.015)
        q = w @ a / w.sum()
        delta = q - p
        return p + delta * min(1.0, 0.24 / max(np.linalg.norm(delta), 1.0e-12))

    return np.stack([center(draws[i], draws[1 - i], p) for i, p in enumerate(anchors)])
