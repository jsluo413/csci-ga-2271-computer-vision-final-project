from itertools import combinations
from math import comb
import numpy as np
import pytest
from neuromend.sampling_coverage import missed, coverage


def test_miss_probability_against_enumeration():
    for size in range(1, 10):
        for count in range(size + 1):
            for draws in range(size + 1):
                misses = sum(
                    all(i >= count for i in ids) for ids in combinations(range(size), draws)
                )
                assert missed(size, count, draws) == pytest.approx(misses / comb(size, draws))


@pytest.mark.parametrize("budget", range(5))
def test_reserving_the_closest_site_of_each_piece(budget):
    piece = np.array([0, 0, 1, 2])
    d = np.array([0.1, 0.2, 0.3, 1.2])

    def measure(weight, guard):
        return coverage(
            piece,
            d,
            d > 1,
            {0: 1, 1: 1, 2: 0},
            {0: False, 1: False, 2: True},
            budget,
            0.5,
            weight,
            guard,
        )

    samples = list(combinations(piece, budget))
    expected = sum(len(set(x)) for x in samples) / len(samples)
    assert measure(None, False)["pieces"][1] == pytest.approx(expected)
    assert measure(2, True)["pieces"][1] == pytest.approx(min(budget, 3))
