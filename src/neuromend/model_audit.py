"""Measure contributions to the gradient at fixed Context weights."""

import numpy as np
import torch
from . import reconnect_hard as hard
from .reconnect_net import objective
from .reconnect_train import forward


def graph_stats(pieces, nb):
    # A neighbor on the other endpoint's fragment need not be a third fragment.
    own = pieces.reshape(-1)
    other = pieces[:, ::-1].reshape(-1)
    present = nb >= 0
    senders = own[nb]
    third = present & (senders != own[:, None]) & (senders != other[:, None])
    return np.stack([present.sum(1), third.sum(1)], axis=1).reshape(-1, 2, 2)


def component_gradients(model, batch, aux, tc, share):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch["xyz"].is_cuda):
        score, offset = forward(model, batch)
    base, _ = objective(score, offset, batch, tc)
    args, y, weights = aux
    logits, _ = model(*args)
    extra = hard.query_bce(logits, y, weights)
    # Retain the exact reduction and coefficients used by objective().
    keys = ["w_edge", "w_site", "w_rank"]
    zeros = {k: torch.zeros_like(batch[k]) for k in keys}
    terms = []
    for key in keys:
        isolated = {**batch, **zeros, key: batch[key]}
        # balanced ranking has its own weight tensor. Disable both rank terms together.
        config = tc if key == "w_rank" else dict(tc, lambda_rank=0.0)
        loss, _ = objective(score, offset, isolated, config)
        terms.append((1 - share) * loss)
    terms.append(share * extra)
    params = tuple(model.parameters())

    def gradient(loss):
        grad = torch.autograd.grad(loss, params, retain_graph=True)
        by_parameter = dict(zip(params, grad, strict=True))
        q = by_parameter[model.attention.query.weight]
        k, v = by_parameter[model.attention.key_value.weight].chunk(2)
        return torch.cat([p.flatten() for p in grad]), torch.stack([q.norm(), k.norm(), v.norm()])

    combined, _ = gradient((1 - share) * base + share * extra)
    components, attention = zip(*(gradient(term) for term in terms), strict=True)
    grads = torch.stack(components)
    norms = grads.norm(dim=1)
    # bf16 backward rounds the joint calculation separately from isolated terms.
    residual = (combined - grads.sum(0)).norm() / combined.norm()
    return torch.cat(
        [
            torch.stack(terms).detach(),
            norms,
            combined.norm()[None],
            residual[None],
            attention[2],
            attention[3],
        ]
    )
