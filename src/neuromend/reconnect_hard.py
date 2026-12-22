import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from .reconnect_data import rotations
from .neighbor_probe import predict


def validate_partitions(blocks, regular):
    """Split identity is global across sources, including regular scenes with no labels."""
    data = pd.concat([regular, blocks[["body", "group", "part"]]], ignore_index=True)
    if (
        data[["body", "group", "part"]].isna().any().any()
        or set(blocks.part) != {"fit", "review"}
        or set(data.part) != {"fit", "review"}
        or data.groupby("body").group.nunique().max() != 1
        or any(data.groupby(k).part.nunique().max() != 1 for k in ("body", "group"))
    ):
        raise ValueError("Blocks and ordinary events must use the same body/type splits")
    if pd.concat([blocks["first"], blocks["second"]]).duplicated().any():
        raise ValueError("Reused site")


def epoch_blocks(size, steps, rng):
    """Keep all four scenes together and visit each fit block exactly once."""
    if steps < 1 or size < steps:
        raise ValueError("Expected at least one full block per regular update")
    return np.array_split(rng.permutation(size), steps)


def block_inputs(blocks, ids, rng, rotate):
    n = len(ids)
    ids = torch.as_tensor(ids, device=blocks.device)
    repeat = torch.as_tensor(rng.integers(blocks.draws, size=n), device=blocks.device)
    matrix = torch.as_tensor(rotations(n, rng), device=blocks.device) if rotate else None
    return blocks.inputs(ids, repeat, matrix), blocks.data["target"][ids], blocks.weight[ids]


def query_bce(scores, target, weights):
    # Candidate zero is the only labelled edge in each scene. Keep the row and
    # column axes out of the model and use them only here to reduce each block.
    logits = scores.view(-1, 2, 2, 3)[..., 0].float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (bce.mean((1, 2)) * weights).mean()


def evaluate(model, blocks, mask, tol):
    logits = predict(model, blocks, mask)
    if mask or model.mode != "context":
        if np.abs(logits[:, :, 0] - logits[:, :, 1]).max() > tol:
            raise ValueError("A shape-blind scorer separated identical query inputs")
    return logits
