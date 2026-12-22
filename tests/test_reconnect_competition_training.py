"""Tiny loss, packing and checkpoint invariants. Use the models extra."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Run in an environment with PyTorch") from exc

from neuromend.reconnect_data import Event, Packed
from neuromend.reconnect_net import objective, rank_terms
from neuromend.reconnect_ranking import balanced_mass
from neuromend.reconnect_train import initialize, validate_checkpoint


def options(mode="top1", share=1.0):
    return dict(
        mode=mode, share=share, ambiguous_um=0.1, strata=dict(easy=0.2, ambiguous=0.3, hard=0.5)
    )


def event(body="1", skip_only=False):
    # Two targets in one event, one unlabelled alternative and one partner distractor.
    centers = np.zeros((8, 2, 3))
    centers[:, 1, 0] = [0.6, 0.3, 0.2, 0.4, 0.1, 0.15, 0.5, 0.55]
    x = dict(
        centers=centers,
        xyz=np.zeros((8, 3, 2, 512, 3), np.float32),
        pieces=np.array([[0, 1]] * 5 + [[0, 2], [1, 2], [1, 2]]),
    )
    label = np.array([1, 1, 0, 0, -1, 0, 1, 0])
    rank = [[0, 5], [1, 5], [6, 5]]
    if not skip_only:
        rank += [[0, 2], [0, 3], [1, 2], [1, 3], [6, 7]]
    y = dict(
        y_edge=label,
        delta=np.zeros_like(centers),
        edge_mask=label >= 0,
        site_mask=np.repeat((label == 1)[:, None], 2, 1),
        kind=np.array(
            [
                "pos",
                "pos",
                "wrong_site",
                "wrong_site",
                "unknown",
                "skip_middle",
                "pos",
                "wrong_site",
            ]
        ),
        target=np.array([0, 0, 0, 0, 0, -1, 1, 1]),
        rank=np.array(rank),
    )
    return Event(
        dict(body=body, key=body + "_case", proposal=1, arm="expansion"),
        x,
        y,
        np.full((16, 2), -1, int),
    )


class RankingTest(unittest.TestCase):
    def test_top1_and_mean_match_manual_and_gradients(self):
        pack = Packed([event()], "cpu", True, site_rank=options())
        self.assertEqual(pack.site_rank.table.stratum.tolist(), ["hard", "ambiguous"])
        b = pack.batch([0], 0)
        score = torch.tensor([1.0, 3.0, 0.0, 4.0, 100.0, 7.0, 2.0, 1.0], requires_grad=True)
        sp = torch.nn.functional.softplus
        base, top = rank_terms(score, b, dict(site_rank=options()))
        _, mean = rank_terms(score, b, dict(site_rank=options("mean")))
        torch.testing.assert_close(
            top, 0.625 * sp(score[3] - score[1]) + 0.375 * sp(score[7] - score[6])
        )
        manual = sp(score[[2, 3, 2, 3]] - score[[0, 0, 1, 1]]).mean()
        torch.testing.assert_close(mean, 0.625 * manual + 0.375 * sp(score[7] - score[6]))
        (gradient,) = torch.autograd.grad(top, score, retain_graph=True)
        self.assertEqual(gradient.nonzero().flatten().tolist(), [1, 3, 6, 7])
        self.assertLess(gradient[1], 0)
        self.assertGreater(gradient[3], 0)
        (original,) = torch.autograd.grad(base, score)
        self.assertGreater(original[5], 0)
        self.assertEqual(original[4], 0)

    def test_reordered_batch_keeps_distinct_references_and_empty_events(self):
        pack = Packed(
            [event(), event("2", skip_only=True), event("3")], "cpu", True, site_rank=options()
        )
        for mode in ("mean", "top1"):
            cfg = dict(site_rank=options(mode, 0.4), lambda_site=2.0, lambda_rank=1.0)
            scores = torch.arange(24, dtype=torch.float32).reshape(3, 8)
            scores[2] = -scores[2]

            def terms(ids):
                b = pack.batch(ids, 0)
                return objective(scores[ids].flatten(), b["delta"], b, cfg)[1]

            torch.testing.assert_close(
                terms([2, 0, 1]), torch.stack([terms([i]) for i in range(3)]).mean(0)
            )
            b = pack.batch([1], 0)
            base, site = rank_terms(scores[1], b, cfg)
            self.assertGreater(base, 0.0)
            self.assertEqual(site, 0.0)

    def test_zero_share_exact_original_loss(self):
        s = torch.arange(8, dtype=torch.float32)
        cfg = dict(lambda_site=2.0, lambda_rank=1.0)
        b = Packed([event()], "cpu", True, site_rank=options(share=0.0)).batch([0], 0)
        self.assertNotIn("site_rank", b)
        expected = objective(s, b["delta"], b, cfg)
        actual = objective(s, b["delta"], b, dict(cfg, site_rank=options(share=0.0)))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_stratum_body_cut_then_variant(self):
        df = pd.DataFrame(
            dict(
                body=["a", "a", "a", "b", "b", "c"],
                cut=[1, 1, 2, 3, 3, 4],
                key=list("ABCDEF"),
                stratum=["hard"] * 4 + ["ambiguous", "easy"],
            )
        )
        np.testing.assert_allclose(
            balanced_mass(df, options()["strata"]), [0.0625, 0.0625, 0.125, 0.25, 0.3, 0.2]
        )
        with self.assertRaises(ValueError):
            balanced_mass(df, dict(hard=1.0, ambiguous=-1.0, easy=0.0))

    def test_invalid_labels_or_mode_fail(self):
        for negative in (4, 7):
            bad = event()
            bad.y["rank"][3, 1] = negative
            with self.assertRaises(ValueError):
                Packed([bad], "cpu", True, site_rank=options())
        with self.assertRaises(ValueError):
            Packed([event()], "cpu", True, site_rank=options("typo"))

    def test_external_checkpoint_keeps_geometry_and_source_contract(self):
        old = dict(main="m", extra="e", fixed="f", model={"width": 64}, graph={"same": 12})
        ck = dict(config=old, mode="context", seed=1)
        new = dict(old, expansion="n", train={"site_rank": options()})
        validate_checkpoint(ck, "context", 1, new)
        for k in ("main", "extra", "fixed", "model", "graph"):
            with self.assertRaises(ValueError):
                validate_checkpoint(ck, "context", 1, {**new, k: "mismatch"})
        with self.assertRaises(ValueError):
            validate_checkpoint(ck, "context", 2, new)

    def test_initialize_audits_actual_fit_keys_and_hard_blocks(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            base = dict(fixed="fixed", model={}, graph={})
            records = []
            for i, name in enumerate(("main", "extra"), start=1):
                path = run / name
                path.mkdir()
                base[name] = str(path)
                row = dict(
                    key=f"ev{i}", body=str(i), group=f"g{i}", part="fit" if i == 1 else "review"
                )
                records.append(row)
                pd.DataFrame([row]).to_csv(path / "events.csv", index=False)
            base["hard"] = dict(root=tmp, loss_share=0.2)
            pd.DataFrame([records[0]]).drop(columns="part").to_csv(run / "fit.csv", index=False)
            blocks = pd.DataFrame(records).assign(first=["a", "c"], second=["b", "d"])
            blocks.to_csv(run / "blocks.csv", index=False)
            blocks.iloc[:1].to_csv(run / "hard_fit.csv", index=False)
            (run / "config.json").write_text(json.dumps(base))
            weights = run / "context_1" / "model.pt"
            weights.parent.mkdir()
            model = torch.nn.Linear(1, 1)
            state = {k: torch.ones_like(v) for k, v in model.state_dict().items()}
            torch.save(dict(config=base, mode="context", seed=1, state_dict=state), weights)
            new = dict(base, train=dict(initialize_from=tmp))
            initialize(model, "context", 1, new, run)
            torch.testing.assert_close(model.state_dict(), state)
            info = json.loads((run / "initialization.json").read_text())
            self.assertEqual(
                info["sha256"][str(weights)], hashlib.sha256(weights.read_bytes()).hexdigest()
            )
            blocks.iloc[1:].assign(part="fit").to_csv(run / "hard_fit.csv", index=False)
            with self.assertRaisesRegex(ValueError, "hard_fit"):
                initialize(model, "context", 1, new, run)
            pd.DataFrame([records[1]]).drop(columns="part").to_csv(run / "fit.csv", index=False)
            with self.assertRaisesRegex(ValueError, "fit.csv"):
                initialize(model, "context", 1, new, run)


def test_file_to_ranked_update_and_prediction(tmp_path):
    from neuromend.connection_index import load_event
    from neuromend.reconnect_train import fit_model, predict

    cfg = json.loads(Path("configs/reconnect-v1.json").read_text())
    rank = json.loads(Path("configs/reconnect-competition.json").read_text())["site_rank"]
    rank["mode"] = "top1"
    cfg["train"].update(epochs=1, site_rank=rank)
    points = np.zeros((2, 3, 2, 512, 3), np.float32)
    good = dict(
        slot=0,
        pieces=[3, 7],
        centers=[[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]],
        target=4,
        label="pos",
        site_mask=True,
        y_edge=1,
        y_pair=1,
    )
    good["points_um"] = good["centers"]
    bad = dict(
        good,
        slot=1,
        centers=[[0.0, 1.0, 0.0], [0.3, 1.0, 0.0]],
        label="wrong_site",
        site_mask=False,
        y_edge=0,
    )
    key = "12_demo"
    folder = tmp_path / "bodies"
    folder.mkdir()
    (folder / "12.jsonl").write_text(
        json.dumps(dict(key=key, candidates=[good, {}, bad], rank=[[0, 2]]))
    )
    np.save(folder / "12.npy", points)

    def dataset():
        x, y = load_event(tmp_path, key)
        assert y["target"].tolist() == [4, 4] and y["kind"].tolist() == ["pos", "wrong_site"]
        assert y["rank"].tolist() == [[0, 1]] and "target" not in x and "kind" not in x
        info = dict(key=key, body="12", arm="regular", proposal=1)
        return [Event(info, x, y, np.full((4, 2), -1))]

    train = Packed(dataset(), "cpu", True, site_rank=rank, tie=cfg["train"]["tie"])
    model = fit_model("local", cfg["train"]["seeds"][0], cfg, train, tmp_path, False)
    result = predict(model, Packed(dataset(), "cpu", False), cfg["train"])
    assert result.shape == (2, 7) and np.isfinite(result).all()
