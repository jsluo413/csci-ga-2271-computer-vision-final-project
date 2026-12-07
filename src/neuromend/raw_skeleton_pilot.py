"""Train the raw skeleton ranker on a toy cut or previously mined NPZ forests."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .raw_skeleton_pairs import RawSkeletonScorer, tensor_graph


def toy_cut():
    """At node 3 the true continuation (4) and a decoy (12) are both 1 µm away."""
    xyz = np.array(
        [
            [-3, 0, 0],
            [-2, 0, 0],
            [-1, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
            [3, 0, 0],
            [3, 1, 0],
            [3, 2, 0],
            [2, 2, 0],
            [1, 2, 0],
            [0, 2, 0],
            [0, 1, 0],
        ],
        dtype=float,
    )
    parent = np.arange(len(xyz)) - 1
    parent[4] = -1
    return xyz, parent, np.array([[3, 4, 3, 12]])


def load_forest(path):
    with np.load(path, allow_pickle=False) as data:
        return data["xyz"], data["parent"], data["contrasts"]


def prepare(forest, hops):
    """Each contrast contains two positive endpoint rows followed by two negative rows."""
    xyz, parent, pairs = forest
    pairs = np.asarray(pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 4 or not len(pairs):
        raise ValueError("Expected a nonempty (N, 4) table of contrasts")
    graph, nodes = tensor_graph(xyz, parent, np.unique(pairs), hops)
    return graph, torch.from_numpy(np.searchsorted(nodes, pairs))


def contrast_loss(model, graph, pairs):
    encoded = model.encode(graph)
    a, b, u, v = pairs.T
    positive, dp = model.score(encoded, a, b)
    negative, dn = model.score(encoded, u, v)
    ranking = F.softplus((positive - negative) / 1.0).mean()
    centering = ((dp + dn) / 2).square().mean()
    return ranking + 0.05 * centering


def train(forests, epochs=30, seed=20261207):
    """Use one full update per epoch, weighting each forest equally."""
    if epochs < 1:
        raise ValueError("Expected at least one update")
    torch.manual_seed(seed)
    model = RawSkeletonScorer()
    examples = [prepare(forest, len(model.layers)) for forest in forests]
    if not examples:
        raise ValueError("Expected at least one forest")
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.0001)
    history = []
    for _ in range(epochs):
        optim.zero_grad()
        total = 0.0
        for graph, pairs in examples:
            loss = contrast_loss(model, graph, pairs) / len(examples)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optim.step()
        schedule.step()
        history.append(total)
    return model.eval(), history


@torch.no_grad()
def summarize(model, forests):
    totals = {
        "contrasts": 0,
        "distance_wins": 0,
        "distance_ties": 0,
        "model_wins": 0,
        "model_ties": 0,
    }
    for forest in forests:
        graph, pairs = prepare(forest, len(model.layers))
        xyz = graph[0]
        a, b, u, v = pairs.T
        encoded = model.encode(graph)
        pos = model.score(encoded, a, b)[0]
        neg = model.score(encoded, u, v)[0]
        distance = torch.linalg.vector_norm(xyz[a] - xyz[b], dim=-1)
        decoy = torch.linalg.vector_norm(xyz[u] - xyz[v], dim=-1)
        totals["contrasts"] += len(pairs)
        totals["distance_wins"] += (distance < decoy).sum().item()
        totals["distance_ties"] += (distance == decoy).sum().item()
        totals["model_wins"] += (pos < neg).sum().item()
        totals["model_ties"] += (pos == neg).sum().item()
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forests", nargs="*", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    forests = [load_forest(path) for path in args.forests] if args.forests else [toy_cut()]
    model, losses = train(forests, args.epochs)
    if args.save:
        torch.save(model.state_dict(), args.save)
    print(
        json.dumps(
            {
                "input": "npz" if args.forests else "toy",
                "forests": len(forests),
                "parameters": sum(p.numel() for p in model.parameters()),
                "updates": len(losses),
                "first_loss": losses[0],
                "last_loss": losses[-1],
                "training_ranks": summarize(model, forests),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
