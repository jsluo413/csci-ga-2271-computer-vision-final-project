"""Small checks of the pre-cut sampler. No FlyWire files or cuts required."""

from pathlib import Path

import pandas as pd
import pytest

from neuromend import connection_challenge
import yaml


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


@pytest.fixture
def example(monkeypatch):
    opt = read_yaml("configs/competition-expansion.yaml")
    opt["quota"] = dict(fit=3, review=2)
    # Each partition has one type with several bodies and one singleton.
    pool = pd.DataFrame(
        dict(
            body=list("abcdefghij"),
            group=list("AAAABCCCDE"),
            part=["fit"] * 5 + ["review"] * 5,
            V=40000,
            soma="known",
        )
    )
    pool.loc[pool.body == "j", "soma"] = "unknown"

    def census(path, usecols):
        subset = pool.iloc[:5] if path.parent.name == "base" else pool.iloc[5:]
        return subset.assign(nsk=800, union=8)[usecols]

    monkeypatch.setattr(connection_challenge, "read_csv", census)
    return opt, pool.set_index("body")


def test_preserves_types_and_excludes_existing_bodies(example):
    opt, pool = example

    def draw():
        return connection_challenge.choose({"out": Path(".")}, opt, pool, {"a", "f"})

    a = draw()
    pd.testing.assert_frame_equal(a, draw())
    assert set(a.index).isdisjoint({"a", "f", "j"})
    assert a.groupby("part").size().to_dict() == opt["quota"]
    assert a.groupby("part").head(2).group.is_unique
    pd.testing.assert_frame_equal(a[pool.columns], pool.loc[a.index])


@pytest.mark.parametrize("quota", [dict(fit=6, review=2), dict(fit=1), dict(fit=1, review=-1)])
def test_unavailable_or_invalid_quota_fails_before_cuts(example, quota):
    opt, pool = example
    with pytest.raises(ValueError):
        connection_challenge.choose({"out": Path(".")}, dict(opt, quota=quota), pool, set())


def test_original_sampling_keeps_one_per_type(example):
    _, pool = example
    opt = read_yaml("configs/connection-challenge.yaml")
    a = connection_challenge.choose({"out": Path(".")}, opt, pool, set())
    assert a.group.is_unique and set(a.group) == set("ABCD")


def test_duplicate_body_across_census_files(example, monkeypatch):
    opt, pool = example

    def repeated(path, usecols):
        return pd.DataFrame(dict(body=["a"], nsk=[800], union=[8]))

    monkeypatch.setattr(connection_challenge, "read_csv", repeated)
    with pytest.raises(ValueError, match="Duplicate census"):
        connection_challenge.choose({"out": Path(".")}, opt, pool, set())
