"""invariants on tiny synthetic events. Run in an environment with PyTorch."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Run neural tests in an environment with PyTorch") from exc

from neuromend.connection_index import event_arrays
from neuromend.reconnect_data import Event, Packed, centered, rotations, term_weights
from neuromend.reconnect_net import Reconnector, objective


CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/reconnect-v1.json").read_text())


def mock_event():
    centers = np.array(
        [[[0, 0, 1], [0, 1, 1]], [[0, 2, 1], [0, 3, 1]], [[0, 4, 1], [0, 5, 1]]], dtype=float
    )
    rows = [
        dict(
            slot=i,
            pieces=[8, 5 + i],
            centers=c,
            y_edge=y,
            y_pair=1,
            site_mask=y == 1,
            points_um=c + 0.125,
        )
        for i, (y, c) in enumerate(zip([1, -1, 0], centers))
    ]
    rows.insert(1, dict(reason="bad"))
    x, y = event_arrays(
        dict(candidates=rows, rank=[[0, 3]]), np.zeros((3, 3, 2, 512, 3), np.float32)
    )
    y["target"] = np.array([0, -1, 0])
    nb = np.array([[2, 4], [3, 5], [-1, -1], [-1, -1], [0, 2], [1, 3]])
    return Event(dict(body="123"), x, y, nb)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(CFG["train"]["seeds"][0])
        self.e = mock_event()
        self.centers = torch.tensor(self.e.x["centers"], dtype=torch.float32)
        self.pieces = torch.tensor(self.e.x["pieces"])
        self.xyz = torch.randn(3, 2, 16, 3)
        self.nb = torch.tensor(self.e.nb)

    def test_center_and_indices(self):
        np.testing.assert_array_equal(self.e.y["rank"], [[0, 2]])
        np.testing.assert_array_equal(centered(self.e.x)[0, 0, :, 0, 1], [0.5, -0.5])
        np.testing.assert_allclose(self.e.y["delta"][0], 0.125)
        self.assertEqual(self.e.y["edge_mask"].tolist(), [True, False, True])

    def test_swap(self):
        for mode in CFG["train"]["modes"]:
            model = Reconnector(mode, CFG["model"])
            s, d = model(self.xyz, self.centers, self.pieces, self.nb)
            flip = torch.arange(6) ^ 1
            p, q = model(
                self.xyz.flip(1),
                self.centers.flip(1),
                self.pieces.flip(1),
                torch.where(self.nb[flip] >= 0, self.nb[flip] ^ 1, -1),
            )
            torch.testing.assert_close(s, p)
            torch.testing.assert_close(d.flip(1), q)

    def test_context_and_ablation(self):
        x = self.xyz.clone()
        x[1] *= 100  # unlabelled alternative
        for mode, mask in [
            ("local", False),
            ("context", False),
            ("context", True),
            ("geometry", False),
        ]:
            model = Reconnector(mode, CFG["model"])
            s, _ = model(self.xyz, self.centers, self.pieces, self.nb, mask)
            u, _ = model(x, self.centers, self.pieces, self.nb, mask)
            self.assertEqual(bool((s[0] - u[0]).abs() > 1e-6), mode == "context" and not mask)
            same, _ = model(self.xyz, self.centers + 10, 100 - self.pieces, self.nb, mask)
            torch.testing.assert_close(s, same)

    def test_ragged_batches_and_masks(self):
        pack = Packed([self.e, mock_event()], "cpu", True)
        b = pack.batch([1, 0], 0)
        self.assertEqual(b["rank"].tolist(), [[0, 2], [3, 5]])
        self.assertEqual(b["nb"][6].tolist(), [8, 10])
        score = torch.zeros(6, requires_grad=True)
        shift = torch.zeros(6, 2, 3, requires_grad=True)
        loss, terms = objective(score, shift, b, CFG["train"])
        loss.backward()
        self.assertTrue(torch.isfinite(terms).all())
        self.assertTrue(score.grad[0] < 0 and score.grad[2] > 0 and score.grad[1] == 0)
        self.assertTrue(shift.grad[1:3].eq(0).all())

    def test_balanced_and_empty(self):
        other = mock_event()
        other.info["body"] = "456"
        other.y["rank"] = np.empty((0, 2), int)
        weights = term_weights([self.e, self.e, other])
        self.assertAlmostEqual(weights["w_edge"][:6].sum(), weights["w_edge"][6:].sum())
        self.assertAlmostEqual(weights["w_rank"].sum(), 3.0)
        b = Packed([other], "cpu", True).batch([0], 0)
        _, terms = objective(torch.zeros(3), torch.zeros(3, 2, 3), b, CFG["train"])
        self.assertEqual(terms[-1], 0)

    def test_shared_augmentation(self):
        rot = rotations(1, np.random.default_rng(CFG["train"]["seeds"][0]))
        p = Packed([self.e], "cpu", True)
        a, b = p.batch([0], 0), p.batch([0], 0, rot)
        for name in ("centers", "xyz", "delta"):
            torch.testing.assert_close(a[name] @ torch.tensor(rot[0]), b[name])

    def test_fit_one_batch_and_replay(self):
        from neuromend.reconnect_train import fit_model, predict

        cfg = dict(CFG, train=dict(CFG["train"], epochs=1))
        train = Packed([mock_event()], "cpu", True)
        test = Packed([mock_event()], "cpu", False)
        with TemporaryDirectory() as dest:
            model = fit_model("local", cfg["train"]["seeds"][0], cfg, train, Path(dest), False)
            predictions = predict(model, test, cfg["train"])
            self.assertEqual(predictions.shape, (3, 7))
            self.assertTrue(np.isfinite(predictions).all())
            self.assertTrue((Path(dest) / "model.pt").is_file())
