import json
from pathlib import Path

import numpy as np
import pytest

from neuromend.fracture import check, fracture
from neuromend.metrics import score_edges
from neuromend.skeleton_fragments import baseline_gaps, fragments_from_parent


def test_seeded_line_and_oracle():
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs/fracture.json").read_text())
    cfg.update(gap_csv=root / cfg["gap_csv"], mix={"ball": 1}, min_events=1, rate_per_mm=0)
    x = np.arange(401) * 0.25
    f = fragments_from_parent(
        np.column_stack((x, x * 0, x * 0)), np.ones(len(x)), np.arange(len(x)) - 1
    )

    def cut():
        return fracture(f, cfg, np.random.default_rng(7))

    res = cut()
    check(f, res)
    assert np.array_equal(res.orig_node, cut().orig_node)
    assert len(res.fractures) == 1
    reference = res.index([e.node for e in res.fractures[0].ends])
    a, b, d = baseline_gaps(res.frags)
    assert sorted(reference) == sorted([a.item(), b.item()])
    assert score_edges(res, a, b, 1.0, d)[-1]["n_site_ok"] == 1
    with pytest.raises(ValueError, match="forest"):
        score_edges(res, [a[0], b[0]], [b[0], a[0]], 1.0)
