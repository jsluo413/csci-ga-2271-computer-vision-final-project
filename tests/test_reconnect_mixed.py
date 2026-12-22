"""Invariants for the auxiliary stream, with no file or GPU dependencies."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Run the mixed training tests in an environment with PyTorch") from exc

from neuromend.neighbor_data import crossed_inputs
from neuromend.neighbor_probe import Blocks
from neuromend.reconnect_hard import block_inputs, epoch_blocks, query_bce, validate_partitions
from neuromend.reconnect_train import step


class MixedTest(unittest.TestCase):
    def test_cross_split_and_site_reuse(self):
        b = pd.DataFrame(
            dict(
                body=["1", "2"],
                group=["a", "b"],
                part=["fit", "review"],
                first=["1_0", "2_0"],
                second=["1_1", "2_1"],
            )
        )
        main = b[["body", "group", "part"]].copy()
        validate_partitions(b, main)
        for changed in (
            b.assign(group=["a", "a"]),
            b.assign(body=["1", "1"]),
            b.assign(second=["1_0", "2_1"]),
            b.assign(part=["review", "fit"]),
        ):
            with self.assertRaises(ValueError):
                validate_partitions(changed, main)

    def test_block_schedule(self):
        parts = epoch_blocks(13, 5, np.random.default_rng(0))
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(13))
        self.assertEqual(sorted(map(len, parts)), [2, 2, 3, 3, 3])
        with self.assertRaises(ValueError):
            epoch_blocks(4, 5, np.random.default_rng(0))

    def test_same_transform_and_isolated_messages(self):
        rng = np.random.default_rng(0)

        def sample():
            sites = [
                dict(
                    centers=np.array([[0.0, 0.0, h], [0.0, 0.0, -h]]),
                    query=rng.normal(size=(3, 2, 5, 3)).astype("f"),
                    middle=rng.normal(size=(3, 5, 3)).astype("f"),
                )
                for h in (0.1, 0.2)
            ]
            return crossed_inputs(sites, dict(same=1, cross=2, radius_um=2))

        rows = pd.DataFrame({"body": ["1", "1", "2"]})
        with patch("neuromend.neighbor_probe.load_block", side_effect=[sample() for _ in range(3)]):
            data = Blocks(None, rows, "cpu", dict(batch_events=12, batch_edges=36))
        (x, c, p, nb), y, w = block_inputs(data, np.arange(3), rng, True)
        torch.testing.assert_close(w, torch.tensor([0.75, 0.75, 1.5]))
        xyz = x.reshape(3, 2, 2, 3, 2, 5, 3)
        torch.testing.assert_close(xyz[:, :, 0, 0], xyz[:, :, 1, 0])
        torch.testing.assert_close(xyz[:, 0, :, 1, 1], xyz[:, 1, :, 1, 1])
        for t in (c, p):
            z = t.reshape(3, 2, 2, 3, *t.shape[1:])
            torch.testing.assert_close(z[:, :, 0], z[:, :, 1])
        self.assertTrue((nb[:, 1] // 6 == torch.arange(len(nb)) // 6).all())
        self.assertEqual(y[0].tolist(), [[0, 1], [1, 0]])

    def test_only_outer_query_supervised(self):
        x = torch.zeros(12, requires_grad=True)
        target = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
        loss = query_bce(x, target, torch.ones(1))
        loss.backward()
        self.assertAlmostEqual(loss.item(), np.log(2))
        self.assertTrue(torch.all(x.grad.view(-1, 3)[:, 1:] == 0))
        torch.testing.assert_close(x.grad[::3], torch.tensor([0.125, -0.125, -0.125, 0.125]))

    def test_joint_update_preserves_regular_and_hard_gradients(self):
        class TwoScores(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(2))

            def forward(self, *args, **kwargs):
                return (self.w[0].expand(1) if args else self.w[1].expand(12)), torch.zeros(1, 2, 3)

        batch = dict(
            xyz=torch.zeros(1),
            centers=None,
            pieces=None,
            nb=None,
            events=1,
            labels=torch.ones(1),
            delta=torch.zeros(1, 2, 3),
            rank=torch.empty(0, 2, dtype=torch.long),
            w_edge=torch.ones(1),
            w_site=torch.zeros(1, 2),
            w_rank=torch.empty(0),
        )
        cfg = dict(lambda_site=1.0, lambda_rank=1.0, clip=10.0)
        for share in (0.0, 0.2, 0.4):
            model = TwoScores()
            aux = ((), torch.zeros(1, 2, 2), torch.ones(1)) if share else None
            step(model, batch, torch.optim.SGD(model.parameters(), lr=1.0), cfg, aux, share)
            torch.testing.assert_close(model.w, torch.tensor([0.5 * (1 - share), -0.5 * share]))


if __name__ == "__main__":
    unittest.main()
