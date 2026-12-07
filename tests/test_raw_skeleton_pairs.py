import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("The raw skeleton pilot requires PyTorch") from exc

from neuromend.raw_skeleton_pairs import RawSkeletonScorer, tensor_graph, tensor_graph_from_edges
from neuromend.raw_skeleton_pilot import prepare, summarize, toy_cut, train


class RawSkeletonTests(unittest.TestCase):
    def test_score_ignores_endpoint_order_and_rigid_motion(self):
        torch.manual_seed(33)
        model = RawSkeletonScorer()
        xyz, parent, _ = toy_cut()
        a, b = np.array([3, 3]), np.array([4, 12])

        def score(points, left, right):
            graph, _ = tensor_graph(points, parent)
            return model.score(model.encode(graph), left, right)

        costs, correction = score(xyz, a, b)
        torch.testing.assert_close(costs, score(xyz, b, a)[0])
        rotation, _ = np.linalg.qr(np.random.default_rng(28).normal(size=(3, 3)))
        moved = score(xyz @ rotation + 42, a, b)[0]
        torch.testing.assert_close(moved, costs, atol=2e-6, rtol=1e-6)
        self.assertLessEqual(correction.abs().max().item(), model.bound)
        costs.sum().backward()
        grad = model.layers[0].message[0].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_local_graph_preserves_scores(self):
        torch.manual_seed(12)
        model = RawSkeletonScorer()
        xyz, parent, pairs = toy_cut()
        full, _ = tensor_graph(xyz, parent)
        local, rows = prepare((xyz, parent, pairs), len(model.layers))
        self.assertLess(len(local[0]), len(xyz))
        for start in (0, 2):
            expected = model.score(model.encode(full), *pairs[:, start : start + 2].T)
            actual = model.score(model.encode(local), *rows[:, start : start + 2].T)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-6)

    def test_crop_preserves_loop_closure(self):
        (_, src, dst), nodes = tensor_graph_from_edges(
            np.eye(4, 3), [0, 1, 2, 2], [1, 2, 0, 3], active=[0], hops=1
        )
        np.testing.assert_array_equal(nodes, [0, 1, 2])
        self.assertCountEqual(
            zip(src.tolist(), dst.tolist()), [(0, 1), (1, 0), (1, 2), (2, 1), (2, 0), (0, 2)]
        )

    def test_coincident_nodes_have_zero_cost(self):
        xyz = np.zeros((4, 3))
        graph, _ = tensor_graph(xyz, [-1, 0, -1, 2])
        model = RawSkeletonScorer()
        cost, correction = model.score(model.encode(graph), [0], [2])
        self.assertEqual(cost.item(), 0)
        self.assertEqual(correction.item(), 0)

    def test_invalid_contrasts_cannot_alias_a_node(self):
        xyz, parent, _ = toy_cut()
        for rows in (
            np.array([[3, 4, -1, 9]]),
            np.array([[3, 4, 0, 13]]),
            np.empty((0, 4), int),
            np.array([[3, 4]]),
        ):
            with self.assertRaises(ValueError):
                prepare((xyz, parent, rows), 3)

    def test_training_resolves_the_distance_tie(self):
        forests = [toy_cut()]
        model, history = train(forests)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 5713)
        self.assertEqual(len(history), 30)
        self.assertLess(history[-1], history[0])
        ranks = summarize(model, forests)
        self.assertEqual(ranks["distance_ties"], 1)
        self.assertEqual(ranks["model_wins"], 1)
