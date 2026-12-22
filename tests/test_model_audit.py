"""Check the signal available to attention with a single visible neighbor."""

import json
from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from neuromend.model_audit import component_gradients, graph_stats
from neuromend.neighbor_data import crossed_inputs
from neuromend.reconnect_net import Reconnector
from neuromend.reconnect_data import Packed
from test_reconnect_v1 import mock_event


def test_single_neighbor_routes_gradients_to_values_only():
    cfg = json.loads(Path("configs/reconnect-mixed.json").read_text())
    seed = cfg["train"]["seeds"][0]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sites = [
        dict(
            centers=np.array([[0, 0, z], [0, 0, -z]]),
            query=rng.normal(size=(3, 2, 16, 3)).astype("f"),
            middle=rng.normal(size=(3, 16, 3)).astype("f"),
        )
        for z in (0.1, 0.2)
    ]
    x, y = crossed_inputs(sites, cfg["graph"])
    nb = x["nb"].reshape(4, 6, -1)
    assert ((nb >= 0).sum(-1) == 1).all()
    assert (graph_stats(x["pieces"][0, 0], nb[0]) == 1).all()
    nb = np.where(nb >= 0, nb + np.arange(4)[:, None, None] * 6, -1)
    args = (
        torch.tensor(x["xyz"][:, :, :, 0].reshape(12, 2, 16, 3), dtype=torch.float32),
        torch.tensor(x["centers"].reshape(12, 2, 3), dtype=torch.float32),
        torch.tensor(x["pieces"].reshape(12, 2)),
        torch.tensor(nb.reshape(24, -1)),
    )
    aux = (args, torch.tensor(y["y_edge"][None, :, :, 0], dtype=torch.float32), torch.ones(1))
    model = Reconnector("context", cfg["model"])
    batch = Packed([mock_event()], "cpu", True).batch([0], 0)
    result = component_gradients(model, batch, aux, cfg["train"], cfg["hard"]["loss_share"])
    assert torch.isfinite(result).all()
    q, k, v = result[-3:]
    assert q == 0 and k == 0 and v > 0
    assert all(p.grad is None for p in model.parameters())
