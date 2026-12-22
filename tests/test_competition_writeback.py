import numpy as np
import pytest
from neuromend.competition_writeback import project, scores
from neuromend.whole_inputs import RawNskForest


def test_offset_projection_and_completion():
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 3.0, 0.0]])
    forest = RawNskForest(xyz, np.ones(4), np.array([[0, 1]]), [10, 12, 14, 18])
    pieces = np.array([[0, 1], [0, 1]])
    centers = xyz[[[1, 2], [0, 2]]]
    scores = np.zeros((2, 7))
    scores[:, 0] = [1.0, 2.0]
    scores[1, 2] = 0.28
    extra = np.array([[1, 2]])
    selected, links = project(forest, pieces, centers, scores, extra, np.array([[14, 18]]))
    assert selected.tolist() == [1]
    assert links.tolist() == [[12, 14], [14, 18]]
    with pytest.raises(ValueError, match="Completion"):
        project(forest, pieces, centers, scores, extra, np.array([[10, 18]]))


def test_disjoint_denominators():
    observed = scores("data/competition-real.csv")
    simulated = scores("data/competition-synthetic.csv")
    assert observed.hits.tolist() == [45, 43, 42, 44, 44]
    assert simulated.hits.tolist() == [98, 121, 134, 130, 130]
    assert simulated.loc["expanded", ["fixed", "broke"]].tolist() == [14, 1]
