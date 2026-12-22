from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from neuromend.whole_inputs import RawNskForest
from neuromend.hemibrain68 import score_hemibrain, recount

from neuromend.hemibrain68 import eligible


def test_coverage_nearer_option_and_reversed_slots():
    # Two admissible alternatives on the same pair. Exact tie goes to the reference.
    geom = SimpleNamespace(cable=lambda a, b: abs(a - b))
    case = SimpleNamespace(
        ref_frag_a=1,
        ref_frag_b=2,
        ref_node_a=10,
        ref_node_b=20,
        oth_frag_a=2,
        oth_frag_b=1,
        oth_node_a=22,
        oth_node_b=12,
    )
    frags = np.array([[1, 2], [2, 1], [1, 2], [1, 2], [1, 3], [-1, -1]])
    nodes = np.array([[10, 20], [20, 10], [11, 21], [12, 22], [10, 20], [-1, -1]])
    pair, ok = eligible(geom, frags, nodes, case, 2.0)
    assert pair.tolist() == [True, True, True, True, False, False]
    assert ok.tolist() == [True, True, True, False, False, False]
    assert eligible(geom, frags, nodes, case, 0.5)[1].sum() == 2


def test_coverage_partner_competition_no_options():
    geom = SimpleNamespace(cable=lambda a, b: abs(a - b))
    case = SimpleNamespace(
        ref_frag_a=1,
        ref_frag_b=2,
        ref_node_a=10,
        ref_node_b=20,
        oth_frag_a=2,
        oth_frag_b=3,
        oth_node_a=20,
        oth_node_b=30,
    )
    empty = np.empty((0, 2), int)
    assert not any(x.any() for x in eligible(geom, empty, empty, case, 1.0))
    frags = np.array([[2, 3], [2, 1]])
    nodes = np.array([[20, 30], [20, 12]])
    pair, ok = eligible(geom, frags, nodes, case, 1.0)
    assert pair.tolist() == [False, True] and not ok.any()


def test_frozen_predictions_scored_along_cable():
    xyz = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 0.01, 0], [0.0, 0.02, 0]])
    forest = RawNskForest(xyz, np.ones(4), [[0, 1], [1, 2]], [10, 11, 12, 13])
    cases = pd.DataFrame(
        [
            dict(
                case_uid="a",
                body=1,
                stratum="test",
                outcome="",
                heal_correct=False,
                ref_frag_a=0,
                ref_node_a=10,
                ref_frag_b=1,
                ref_node_b=13,
                oth_frag_a=0,
                oth_node_a=12,
                oth_frag_b=1,
                oth_node_b=13,
            )
        ]
    )

    def score(nodes, limit=2.0):
        pred = pd.DataFrame([dict(body=1, frag_a=1, node_a=13, frag_b=0, node_b=n) for n in nodes])
        return score_hemibrain(
            cases, {1: dict(forest=forest)}, pred, dict(site_tol_um=0.5, cable_search_um=limit)
        ).result.iloc[0]

    assert [score(nodes) for nodes in ([10], [11], [12], [10, 12])] == [
        "right",
        "miss",
        "wrong",
        "both",
    ]
    with pytest.raises(ValueError, match="search radius"):
        score([10], 0.2)


def test_two_sources_and_tolerances():
    f = pd.read_csv("data/hemibrain.csv")
    one = f[f.tol_um == 1.0]
    assert one.body.nunique() == 59 and len(one) == 68
    assert recount(one).hits.tolist() == [41, 59, 61, 62, 62]
    assert recount(f[f.tol_um == 0.5]).hits.tolist() == [41, 57, 59, 60, 61]
    assert one.groupby("source").weighted_context.sum().to_dict() == dict(mined1=21, v2=41)
