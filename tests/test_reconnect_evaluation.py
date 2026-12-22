"""data and paired-metric checks, independent of torch."""

import numpy as np
import pandas as pd
import pytest

from neuromend.reconnect_eval import comparison, fixed_results, references, summarize


def sample():
    y = [1, 1, 1, 0, 0, -1]
    targets = [0, 0, 1, 0, -1, -1]
    rows = [
        dict(
            y_edge=v,
            target=t,
            centers=np.zeros((2, 3)),
            points_um=np.zeros((2, 3)),
            label=(
                "unknown" if v < 0 else "pos" if v > 0 else "skip_middle" if t < 0 else "wrong_site"
            ),
        )
        for v, t in zip(y, targets)
    ]
    meta = dict(key="abc", proposal=1, body="999", arm="double")
    return [
        (
            meta,
            dict(refs=3),
            rows,
            np.arange(6),
            np.array(y),
            np.array([0.6, 0.5, 0.7, 0.3, 0.6, 0.1]),
            {0: {3, 4}, 1: {4}, 2: set()},
            0,
        )
    ]


def test_target_level_competition_and_unknown():
    data = sample()
    base, ev = references(data, None, 0)
    assert base.result.tolist() == ["wrong", "wrong", "no_positive"]
    assert ev.top.tolist() == ["unknown"]
    pred = np.zeros((6, 7))
    pred[:, 0] = [0, 1, 0.2, 0.8, 0.2, 2.0]
    test, ev = references(data, pred, 0)
    assert test.result.tolist() == ["right", "tie", "no_positive"]
    assert test.pos[0] == 1 and ev.top[0] == "unknown"
    pred[:, 0] = [0, 0.7, 0.9, 0.8, 0.3, 2.0]
    ctx, _ = references(data, pred, 0)
    rows = comparison(
        pd.concat(
            [test.assign(method="local", seed="mean"), ctx.assign(method="context", seed="mean")]
        ),
        base,
    )
    summary = summarize(rows, ["method"])
    assert summary.at["context", "lost"] == 1
    assert summary.at["context", "gained"] == 0  # tie is not a wrong-to-right transition
    assert summary.at["context", "rankable_cuts"] == 1
    assert np.isnan(summary.at["context", "retention"])


def test_fixed_pair_uses_raw_query_scores():
    ix = pd.DataFrame(
        dict(
            body=["x", "x"],
            group=["g", "g"],
            proposal=[1, 1],
            arm=["single", "double"],
            start=[0, 2],
            query=[1, 0],
        )
    )
    r = fixed_results(ix, np.array([10.0, 1.0, 1.0, -10.0]), 0)
    assert r.tie.all()


def test_mixed_review_pairs_by_both_sites():
    pytest.importorskip("yaml")
    from neuromend.reconnect_mix_eval import paired_interval

    base = pd.DataFrame(
        dict(
            body=["1", "2", "3"],
            group=["a", "a", "b"],
            first=["a1", "b1", "c1"],
            second=["a2", "b2", "c2"],
            ordered=[0, 1, 1],
        )
    )
    treat = base.assign(ordered=[1, 2, 2]).iloc[::-1]
    settings = dict(bootstrap=30, stream_seed=0)
    assert paired_interval(base, treat, settings) == dict(delta=0.5, low=0.5, high=0.5)
    with pytest.raises(ValueError, match="Paired controls"):
        paired_interval(base, treat.iloc[:2], settings)


def test_mesh_paths_and_fragment_reservation():
    from neuromend.reconnect_graph import graph

    # Close in space but far along a folded piece. A second query repeats vertex zero.
    x = np.array(
        [
            [0, 0, 0],
            [3, 0, 0],
            [3, 1, 0],
            [0, 0.1, 0],
            [3, 2, 0],
            [0.2, 0, 0],
            [0.3, 0, 0],
            [0.4, 0, 0],
            [0.5, 0, 0],
            [0.6, 0, 0],
        ]
    )
    faces = np.array([[0, 1, 2], [1, 2, 4], [2, 3, 4], [5, 6, 7]])
    v = np.array([[0, 5], [0, 6], [3, 7], [8, 9]])
    p = np.array([[1, 2], [1, 2], [1, 2], [3, 4]])
    opts = dict(same=1, cross=3, radius_um=1.0, chunk=2, tolerance_um=1e-6)
    nb = graph(x, faces, v, x[v], x[v], p, opts, np.random.default_rng(0))
    assert nb[0, 0] == -1 and set(p.ravel()[nb[0, 1:]]) == {2, 3, 4}
    assert not any(a in nb[0] for a in (0, 1, 2, 4))
