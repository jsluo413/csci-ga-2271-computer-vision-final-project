"""Small checks of the pre-cut sampler. No FlyWire files or cuts required."""

from pathlib import Path

import pandas as pd
import pytest

from neuromend import connection_challenge
from neuromend.competition_corruption import check_config, variants
from neuromend.competition_scale_nsk import select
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


def test_scale_is_strictly_review_and_every_rival_gets_same_widths(example):
    _, pool = example
    opt = read_yaml("configs/competition-scale.yaml")
    opt["quota"] = {"review": 2}
    a = connection_challenge.choose({"out": Path(".")}, opt, pool, {"f"})
    assert a.part.eq("review").all() and a.group.is_unique and "f" not in a.index
    opt["quota"]["fit"] = 1
    with pytest.raises(ValueError):
        connection_challenge.choose({"out": Path(".")}, opt, pool, set())

    cfg = read_yaml("configs/competition-corruption.yaml")
    cfg["screen"].update(opt["screen"])
    cfg["bodies"] = [1]
    cfg["fixed_widths_um"] = opt["scale_control"]["fixed_widths_um"]
    cohort = pd.DataFrame({"arm": ["explore"], "split": ["train"]}, index=[1])
    check_config(cfg, {"bodies": [1]}, cohort)
    for rival in (0.45, 1.26):
        generated = list(variants(dict(other_um=rival), cfg))
        assert generated == [(key, width, False) for key, width in cfg["fixed_widths_um"].items()]

    cfg["fixed_widths_um"]["wide"] = cfg["screen"]["min_chord_um"]
    with pytest.raises(ValueError, match="fixed-scale"):
        check_config(cfg, {"bodies": [1]}, cohort)


def test_nsk_inventory_ignores_answer_and_candidate_coverage():
    rows = pd.DataFrame(
        dict(
            body=["1", "1", "2", "2"],
            key=["1_a", "1_b", "2_a", "2_b"],
            part="review",
            references=[1, 1, 0, 1],
            covered=[0, 1, 0, 0],
        )
    )
    expected = select(rows)
    assert list(expected.columns) == ["body", "key"] and list(expected.key) == ["1_a", "1_b", "2_b"]
    pd.testing.assert_frame_equal(expected, select(rows.assign(covered=0)))
    assert list(select(rows, 2).key) == ["1_a", "2_b"]
    with pytest.raises(ValueError, match="review"):
        select(rows.assign(part="fit"))
