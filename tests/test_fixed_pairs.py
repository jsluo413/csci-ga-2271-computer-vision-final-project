from types import SimpleNamespace

import pandas as pd
import pytest

from neuromend.fixed_pairs import move_sites, summarize


@pytest.mark.parametrize("reverse", [False, True])
def test_relocate_only_the_selected_link(reverse):
    link = (1, 0, 21, 11) if reverse else (0, 1, 11, 21)
    edges = pd.DataFrame(
        [link, (0, 1, 10, 20), (1, 2, 22, 30)], columns=["frag_a", "frag_b", "node_a", "node_b"]
    )
    pick = SimpleNamespace(frag_a=0, frag_b=1, heal_a=11, heal_b=21, node_a=12, node_b=23)
    result = move_sites(edges, pick)
    assert tuple(edges.iloc[0]) == link
    assert tuple(result.iloc[0]) == ((1, 0, 23, 12) if reverse else (0, 1, 12, 23))
    pd.testing.assert_frame_equal(result.iloc[1:], edges.iloc[1:])
    with pytest.raises(ValueError, match="exactly one"):
        move_sites(edges.iloc[1:], pick)
    with pytest.raises(ValueError, match="exactly one"):
        move_sites(pd.concat([edges, edges]), pick)


def test_repeated_reviews_count_each_fold_separately():
    scores = pd.DataFrame(
        dict(
            arm="S3",
            head="node",
            fold=0,
            tol=1.0,
            case_uid=["a", "b", "c", "d"],
            stratum=["hard", "hard", "hard", "easy"],
            result=["right", "miss", "both", "right"],
            heal_result=["wrong", "right", "wrong", "right"],
            moved=[True, True, True, False],
        )
    )
    out = summarize(pd.concat([scores, scores.assign(fold=1)]))
    assert out.n.tolist() == [4, 3, 4, 3]
    assert out.model.tolist() == [2, 1, 2, 1]
    assert out.broken.eq(1).all() and out.rescued.eq(1).all()
    assert out.kept.tolist() == [1, 0, 1, 0]
    assert out.both_wrong.eq(1).all()
    with pytest.raises(ValueError, match="one row"):
        summarize(pd.concat([scores, scores]))
    with pytest.raises(ValueError, match="Baseline changed"):
        summarize(pd.concat([scores, scores.assign(fold=1, heal_result="right")]))
