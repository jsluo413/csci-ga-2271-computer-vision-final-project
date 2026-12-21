import numpy as np
import pandas as pd

from neuromend.scene_competition import alternatives
from neuromend.scene_windows import matched_rows, window


def test_rivals_include_nonclosest_third_piece_on_either_side():
    # 0--1 has a closer alternate attachment and two different partner options.
    tab = pd.DataFrame(
        [
            (0, 1, 0.0, 0.9),
            (0, 1, 0.05, 0.22),
            (2, 0, 0.75, 0.15),
            (1, 3, 0.92, 2.0),
            (0, 4, 0.4, 0.55),
            (1, 0, 0.88, 0.06),
            (0, 5, 0.0, 2.2),
        ],
        columns=["pa", "pb", "xa", "xb"],
    )
    tab = tab.assign(
        va=range(7),
        vb=range(7, 14),
        ya=0.0,
        za=0.0,
        yb=0.0,
        zb=0.0,
        gap=(tab.xb - tab.xa).abs(),
        aligned=True,
        both_end=True,
        side=False,
    )
    q = tab.iloc[:1].assign(case=0, key="test", body="123")
    rivals = list(alternatives(tab, q, 0.35, 0.55, 2.0))
    assert [(r["rival"], r["side"], r["third"], r["closer"]) for r in rivals] == [
        (1, 0, False, True),
        (2, 0, True, True),
        (3, 1, True, False),
    ]


def test_window_catches_face_with_no_vertex_inside():
    x = np.array([[-4.0, -3.0, 0.0], [4, -3, 0], [0, 4, 0], [5, 5, 5], [6, 5, 5], [5, 6, 5]])
    v, f, p = window(
        x, np.array([[0, 1, 2], [3, 4, 5]]), np.array([0, 0, 0, 1, 1, 1]), np.zeros(3), 1.0
    )
    assert len(v) == 3 and len(f) == 1 and not p.any()
    assert (np.linalg.norm(v, axis=1) > 1).all()


def test_align_pair_by_both_outer_anchors_and_skip_unreadable_rows():
    pos = dict(y_edge=1, target=0, slot=1, label="pos", anchors=[[1, 2, 3], [7, 8, 9]])
    other = dict(pos, target=1)
    skip = dict(pos, y_edge=0, target=-1, label="skip_middle", anchors=pos["anchors"][::-1])
    single = dict(candidates=[{"reason": "bad crop"}, pos])
    double = dict(candidates=[pos, other, skip])
    status, match = matched_rows(single, double, 0.0001)
    assert status == "ok" and match[2:] == (0, 2, -1, 0.0)
    assert matched_rows(single, dict(candidates=[pos, skip]), 0.0001)[0] == "missing_chain_positive"
    assert matched_rows(single, dict(candidates=[pos, other]), 0.0001)[0] == "no_bypass"
    skip["anchors"] = [[7, 8, 9], [1.0, 2.0, 3.01]]
    assert matched_rows(single, double, 0.0001)[0] == "anchor_mismatch"
