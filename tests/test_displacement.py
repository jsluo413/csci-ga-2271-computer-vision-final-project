"""Guard the input boundary on the existing score and offset heads."""

import json
from pathlib import Path
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Install the models extra for neural tests") from exc

from neuromend.reconnect_net import Reconnector
from neuromend.reconnect_train import forward


class DisplacementTests(unittest.TestCase):
    def setUp(self):
        cfg = json.loads(Path("configs/reconnect-mixed.json").read_text())
        torch.manual_seed(cfg["train"]["seeds"][0])
        self.model = Reconnector("displacement", cfg["model"])
        self.centers = torch.tensor(
            [[[1.0, 2.0, 3.0], [2.0, 2.0, 3.0]], [[1.0, 2.0, 3.0], [1.0, 3.0, 3.0]]]
        )

    def test_exact_decoder_features(self):
        seen = []
        self.model.decode.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        score, offset = self.model(None, self.centers, None, None)
        self.assertEqual(score.shape, (2,))
        self.assertEqual(offset.shape, (2, 2, 3))
        (x,) = seen
        self.assertEqual(x.shape, (2, 2, 2 * self.model.width + 4))
        self.assertEqual(torch.count_nonzero(x[..., :-4]), 0)
        torch.testing.assert_close(
            x[..., -4:],
            torch.tensor(
                [
                    [[1.0, 0.0, 0.0, 1.0], [-1.0, 0.0, 0.0, 1.0]],
                    [[0.0, 1.0, 0.0, 1.0], [0.0, -1.0, 0.0, 1.0]],
                ]
            ),
        )

    def test_poison_and_reverse(self):
        self.assertIsNone(self.model.encoder)
        self.assertIsNone(self.model.attention)
        batch = dict(
            xyz=torch.full((2, 2, 4, 3), torch.nan),
            centers=self.centers,
            pieces=None,
            nb=None,
            labels=None,
            delta=None,
        )
        score, offset = forward(self.model, batch)
        self.assertTrue(score.isfinite().all() and offset.isfinite().all())
        other = dict(
            batch,
            xyz=torch.randn_like(batch["xyz"]),
            centers=self.centers.flip(1) + 1,
            pieces=torch.zeros(2, 2),
            nb=torch.full((4, 1), 99),
            labels=torch.ones(2),
        )
        second, shifted = forward(self.model, other, mask=True)
        torch.testing.assert_close(score, second, atol=0, rtol=0)
        torch.testing.assert_close(offset, shifted.flip(1), atol=0, rtol=0)
        (score.sum() + offset.sum()).backward()
        self.assertTrue((self.model.decode[0].weight.grad[:, :-4] == 0).all())

    def test_only_change_the_input_mode(self):
        from neuromend.displacement import matched_config

        top = matched_config("dtop")
        mean = matched_config("dmean")
        self.assertEqual(top["train"]["modes"], ["displacement"])
        self.assertEqual(top["train"]["site_rank"].pop("mode"), "top1")
        self.assertEqual(mean["train"]["site_rank"].pop("mode"), "mean")
        self.assertEqual(top, mean)
