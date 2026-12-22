import numpy as np
import pandas as pd
import pytest

from neuromend.neighbor_data import crossed_inputs, load_block
from neuromend.neighbor_eval import contrasts, margins
from neuromend.neighbor_shape import compare, match
from neuromend.reconnect_graph import graph


def simple_sites():
    rng = np.random.default_rng(0)
    return [
        dict(
            centers=np.array([[0.0, 0.0, h], [0.0, 0.0, -h]]),
            query=rng.normal(size=(3, 2, 4, 3)).astype("f"),
            middle=rng.normal(size=(3, 4, 3)).astype("f"),
        )
        for h in (0.15, 0.2)
    ]


def test_crossed_geometry_and_shape_balance():
    sites = simple_sites()
    opt = dict(same=2, cross=2, radius_um=1.0, tolerance_um=1.0e-5, chunk=2)
    x, y = crossed_inputs(sites, opt)
    assert x["xyz"].shape == (2, 2, 3, 3, 2, 4, 3)
    np.testing.assert_array_equal(y["y_edge"][:, :, 0], [[0, 1], [1, 0]])
    assert y["edge_mask"][:, :, 0].all() and not y["edge_mask"][:, :, 1:].any()
    for i in range(2):
        for k in ["centers", "pieces", "nb"]:
            np.testing.assert_array_equal(x[k][i, 0], x[k][i, 1])
        for j in range(2):
            cloud = x["xyz"][i, j]
            np.testing.assert_array_equal(cloud[0], sites[i]["query"])
            np.testing.assert_array_equal(cloud[1, :, 1], sites[j]["middle"])
            np.testing.assert_array_equal(cloud[2, :, 1], sites[j]["middle"])
            # One anchor per piece. Compare the reduced graph to independently.
            points = np.vstack((sites[i]["centers"], np.zeros(3)))
            p = x["pieces"][i, j]
            actual = graph(
                points,
                np.empty((0, 3), int),
                p,
                points[p],
                points[p],
                p,
                opt,
                np.random.default_rng(1),
            )
            np.testing.assert_array_equal(actual, x["nb"][i, j])


def candidates():
    return pd.DataFrame(
        [
            dict(
                key=f"1_{i}",
                body="1",
                group="A",
                part="fit",
                source=0,
                x=i * 10.0,
                y=0.0,
                z=0.0,
                extent_um=3.0,
                reason="ok",
                rms_um=v,
                low_um=-0.06,
                high_um=0.06,
                bottom_um=-0.14,
                top_um=0.14,
            )
            for i, v in enumerate([0.1, 0.115, 0.116, 0.133])
        ]
    )


RULES = dict(clearance_um=0.02, max_ratio=1.2, strict_ratio=1.05)


def test_maximum_matching_cannot_use_the_same_middle_twice():
    # The closest two are not the optimal choice for the number of distinct sites.
    rows = list(match(candidates(), RULES))
    assert {(r["first"], r["second"]) for r in rows if r["reason"] == "selected"} == {
        ("1_0", "1_1"),
        ("1_2", "1_3"),
    }


def test_bidirectional_clearance_overlap_source_and_radius():
    a, b, _, d = candidates().itertuples()
    assert compare(a, b, RULES)["reason"] == "eligible"
    assert compare(a, b._replace(source=2), RULES)["reason"] == "different_source"
    assert compare(a, b._replace(x=6.0), RULES)["reason"] == "overlap"
    assert compare(a, b._replace(high_um=0.125), RULES)["reason"] == "clearance"
    assert compare(a, b._replace(top_um=0.075), RULES)["reason"] == "clearance"
    assert compare(a, d, RULES)["reason"] == "radius_ratio"


def test_invalid_outer_or_donor_ids(tmp_path):
    from types import SimpleNamespace

    for key in ("2_1", "1_0"):
        with pytest.raises(ValueError):
            load_block(tmp_path, SimpleNamespace(body="1", first=key, second="1_0"))
    with pytest.raises(ValueError):
        crossed_inputs(simple_sites(), dict(same=1, cross=1, radius_um=0.1))


def test_block_margin_eliminates_additive_query_and_middle_effects():
    additive = np.array([[[1.0, 2.0], [3.0, 4.0]]])
    assert margins(additive)[2][0] == 0
    df = contrasts(pd.DataFrame({"body": ["1"]}), additive, 1.0e-6)
    assert df.tie.iloc[0] and df.ordered.iloc[0] == df.reversed.iloc[0] == 1
    good = np.array([[[-2.0, 1.0], [3.0, -4.0]]])
    assert margins(good)[2][0] == margins(good + additive)[2][0] == 5
    row = contrasts(pd.DataFrame({"body": ["1"]}), good, 1.0e-6).iloc[0]
    assert row.correct and row.both_orders and row.all_four
