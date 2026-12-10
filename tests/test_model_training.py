"""Small CPU examples exercise the original candidate and pair-scene array formats."""

import csv
import json
import math
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from neuromend import ladder_model as ladder
from neuromend import site_model as site
from neuromend.model_training import split_bodies


def settings(name):
    return json.loads(
        (Path(__file__).resolve().parents[1] / "configs" / f"{name}.json").read_text()
    )


@pytest.fixture
def split(tmp_path):
    table = tmp_path / "split.csv"
    groups = ["a", "b", "c", "d", "e", "e"]
    records = [f"{i},{group},train" for i, group in enumerate(groups)]
    table.write_text("\n".join(["body,group,split", *records, "6,f,val", "7,g,test"]) + "\n")
    return table


def ladder_record():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 0.9, 0], [0, 0, 0.8]], dtype=np.float32)
    tokens = np.zeros((4, 3, 8), np.float32)
    tokens[:, 1, 0] = [-0.5, 0.5, 0, 0]
    tokens[:, 1, 3] = [-1, 1, 0, 0]
    tokens[:, 1, 6] = 0.5
    tokens[:, :2, 7] = np.array([0.1, 0.2, 0.3, 0.4])[:, None]
    return {
        "ep_xyz": xyz,
        "ep_frag": np.array([0, 1, 1, 2]),
        "ep_skel": tokens,
        "ep_skel_n": np.full(4, 2),
        "c_a": np.zeros(3, int),
        "c_b": np.arange(1, 4),
        "c_d": np.array([1.0, 0.9, 0.8]),
        "c_label": np.array([1, 0, 2]),
        "gt": np.array([[0, 5, 1, 6]]),
    }


def scene_record(body=0):
    rng = np.random.default_rng(body)
    nodes = rng.normal(size=(1, 2, 3, 6)).astype(np.float32)
    nodes[..., 3] = 0.2
    nodes[..., 4] = [1, 2, 3]
    nodes[..., 5] = [0.2, 0.4, 0.6]
    ctx = np.zeros((1, 3, 4), np.float32)
    ctx[..., 3] = [0, 1, 2]
    return {
        "body": np.array([body]),
        "frag": np.array([[0, 1]]),
        "anchor_id": np.array([[11, 21]]),
        "nodes": nodes,
        "nodes_id": np.array([[[11, 12, -1], [21, 22, 23]]]),
        "nodes_cab": np.array([[[0, 2, np.inf], [2, 0, 1]]]),
        "n_nodes": np.array([[2, 3]]),
        "pts": rng.normal(size=(1, 2, 5, 10)).astype(np.float16),
        "n_pts": np.array([[5, 3]]),
        "ctx": ctx,
        "n_ctx": np.array([3]),
        "brk": nodes[:, :, 0, :3].copy(),
    }


def test_train_only_grouped_folds(split):
    kfold = settings("ladder")["kfold"]
    seen = []
    for fold in range(kfold["folds"]):
        fit, held = split_bodies(split, kfold, fold)
        assert not fit & held
        assert (4 in held) == (5 in held)
        assert fit | held == set(range(6))
        seen.extend(held)
    assert sorted(seen) == list(range(6))
    with split.open("a") as f:
        f.write("8,e,test\n")
    with pytest.raises(ValueError, match="overlapping"):
        split_bodies(split, kfold, 0)


def test_hinge_respects_both_negative_classes_and_padding():
    costs = torch.tensor([[1.0, 0.9, 0.8], [1.0, 0.0, 0.0]], requires_grad=True)
    labels = torch.tensor([[0, 1, 2], [0, -1, -1]])
    sites, pairs = ladder.edge_loss(costs, labels, margin=0.25, tau=0.05)
    torch.testing.assert_close(sites, torch.tensor([0.35, 0.0]))
    torch.testing.assert_close(pairs, torch.tensor([0.45, 0.0]))
    (sites + pairs).sum().backward()
    torch.testing.assert_close(costs.grad, torch.tensor([[2.0, -1.0, -1.0], [0, 0, 0]]))


def test_ladder_cost_starts_at_distance_and_radius_is_optional(tmp_path):
    (tmp_path / "bodies").mkdir()
    np.savez(tmp_path / "bodies/0.npz", **ladder_record())
    tensors, groups, _ = ladder.load_bodies(tmp_path, [0], "cpu")
    assert [x.tolist() for x in groups[0]] == [[0], [1], [2]]
    net = ladder.Scorer([8, 12], [8])
    ids = torch.arange(3)
    gen = torch.Generator().manual_seed(1)
    g = ladder.score_g(net, tensors, ids, 5.0, True, gen)
    assert torch.equal(g, torch.zeros(3))
    rotation = torch.eye(3).expand(3, 3, 3)
    features, mask = ladder.side_tokens(tensors, ids, rotation, 1.0, 5.0, False)
    with_radius, _ = ladder.side_tokens(tensors, ids, rotation, 1.0, 5.0, True)
    assert not features[..., 7].any()
    assert (with_radius[..., 7][mask] > 0).all()
    with_radius[..., 7] = 0
    torch.testing.assert_close(features, with_radius)


def test_site_features_ignore_truth_and_node_loss_accepts_all_valid_locations():
    cfg = settings("site-model")
    gen = torch.Generator().manual_seed(2)
    t = site.to_tensors(scene_record(), "cpu")
    cfg["train"]["eval_rotations"] = 1
    b = site.batch_tokens(t, torch.tensor([0]), cfg, gen, train=False)
    lp, ln = torch.zeros_like(b["pm"]).float(), torch.zeros_like(b["nm"]).float()
    ln[~b["nm"]] = -1e4
    _, node = site.losses(lp, ln, b, cfg)
    assert node.item() == pytest.approx((math.log(2) + math.log(3 / 2)) / 2)
    changed = dict(t, cab=t["cab"] + 5, brk=t["brk"] + 10)
    other = site.batch_tokens(changed, torch.tensor([0]), cfg, gen, train=False)
    for key in ("fp", "fn", "fc", "pm", "nm", "cm"):
        torch.testing.assert_close(other[key], b[key])


@pytest.mark.parametrize("rung", ["S1", "S1r", "site"])
def test_train_and_predict_held_out_neurons(tmp_path, split, rung):
    args = Namespace(
        data=tmp_path, split=split, output=tmp_path / "run", fold=0, device="cpu", rung=rung
    )
    cfg = settings("site-model" if rung == "site" else "ladder")
    cfg["train"].update(steps=2, eval_rolls=1)
    fit, held = split_bodies(split, cfg["kfold"], args.fold)
    if rung == "site":
        cfg["model"].update(width=16, layers=1)
        cfg["train"].update(batch=2, eval_rotations=2, pts_per_side=3, log_every=1)
        for body in range(8):
            np.savez(tmp_path / f"{body}.npz", **scene_record(body))
        site.train(args, cfg)
        with (args.output / "pred_scenes.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert {int(r["body"]) for r in rows} == held
        for row in rows:
            assert (row["frag_a"], row["frag_b"]) == ("0", "1")
            for head in ("node", "surf", "both"):
                assert int(row[head + "_a"]) in (11, 12)
                assert int(row[head + "_b"]) in (21, 22, 23)
    else:
        cfg["model"].update(hidden=[8, 16], head=[8])
        cfg["train"].update(reg_candidates=4)
        (tmp_path / "bodies").mkdir()
        with (tmp_path / "bodies.csv").open("w") as f:
            f.write("body,gt_with_pos\n")
            for body in range(8):
                f.write(f"{body},1\n")
                np.savez(tmp_path / "bodies" / f"{body}.npz", **ladder_record())
        ladder.train(args, cfg)
        with np.load(args.output / "scores.npz") as scores:
            assert set(map(int, scores.files)) == held
            for values in scores.values():
                assert values.shape == (3,) and np.isfinite(values).all()
                assert np.any(values != 0)
    manifest = json.loads((args.output / "run.json").read_text())
    assert set(manifest["train"]) == fit and set(manifest["held_out"]) == held
    assert (args.output / "model.pt").stat().st_size > 0
    with (args.output / "log.csv").open(newline="") as f:
        losses = list(csv.DictReader(f))
    assert len(losses) == 2
    assert all(math.isfinite(float(v)) for row in losses for k, v in row.items() if "loss" in k)
