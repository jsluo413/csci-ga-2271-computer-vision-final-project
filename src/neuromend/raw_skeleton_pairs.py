"""Score proposed links using only the visible skeleton, with lengths in micrometers."""

import numpy as np
import torch
from torch import nn


def _rows(values, n):
    rows = np.asarray(values)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
        raise ValueError("Expected a vector of integer node rows")
    if np.any((rows < 0) | (rows >= n)):
        raise ValueError("Node row outside the visible skeleton")
    return rows.astype(np.int64, copy=False)


def tensor_graph(xyz, parent, active=None, hops=None):
    """Use zero-based parent rows, with -1 for each root."""
    parent = np.asarray(parent)
    if parent.shape != (len(xyz),) or parent.dtype.kind not in "iu" or np.any(parent < -1):
        raise ValueError("Expected one parent row or -1 per node")
    child = np.flatnonzero(parent >= 0)
    return tensor_graph_from_edges(xyz, child, parent[child], active, hops)


def tensor_graph_from_edges(xyz, end_a, end_b, active=None, hops=None):
    """Return a bidirectional graph and the original row of each retained node."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite (N, 3) coordinates")
    a, b = _rows(end_a, len(xyz)), _rows(end_b, len(xyz))
    if len(a) != len(b) or np.any(a == b):
        raise ValueError("Each visible edge must have two distinct endpoints")
    src, dst = np.r_[a, b], np.r_[b, a]
    nodes = np.arange(len(xyz))
    if active is not None:
        if not isinstance(hops, (int, np.integer)) or hops < 0:
            raise ValueError("Local graphs require a nonnegative hop count")
        keep = np.zeros(len(xyz), dtype=bool)
        keep[_rows(active, len(xyz))] = True
        for _ in range(hops):
            keep[dst[keep[src]]] = True
        nodes = np.flatnonzero(keep)
        mask = keep[src] & keep[dst]
        src = np.searchsorted(nodes, src[mask])
        dst = np.searchsorted(nodes, dst[mask])
    return tuple(torch.from_numpy(x) for x in (xyz[nodes], src, dst)), nodes


class MessageLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(2 * width + 1, width), nn.SiLU(), nn.Linear(width, 3 * width)
        )
        self.update = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, scalar, vector, src, dst, direction, length):
        along = (vector[src] * direction[:, None]).sum(-1)
        inputs = torch.cat((scalar[src], along, length), dim=-1)
        msg, carry, orient = self.message(inputs).chunk(3, dim=-1)
        vectors = carry[..., None] * vector[src] + orient[..., None] * direction[:, None]
        summed = torch.zeros_like(scalar).index_add_(0, dst, msg)
        vector = vector + torch.zeros_like(vector).index_add_(0, dst, vectors)
        norms = torch.linalg.vector_norm(vector, dim=-1)
        update = self.update(torch.cat((scalar, summed, norms), dim=-1))
        return self.norm(scalar + update), vector


class RawSkeletonScorer(nn.Module):
    """Symmetric Euclidean link cost plus a learned, distance-gated correction."""

    def __init__(self, width=12, layers=3, bound=3.0, gate=(0.8, 0.95, 0.2)):
        super().__init__()
        onset, slope, dead = gate
        if not (bound > 0 and onset > 0 and 0 <= slope <= 1 and dead >= 0):
            raise ValueError("Invalid distance gate or correction bound")
        self.initial = nn.Parameter(torch.ones(width))
        self.layers = nn.ModuleList(MessageLayer(width) for _ in range(layers))
        self.head = nn.Sequential(
            nn.Linear(5 * width, 2 * width), nn.SiLU(), nn.Linear(2 * width, 1)
        )
        self.bound = bound
        self.gate = gate

    def encode(self, graph):
        xyz, src, dst = graph
        offset = (xyz[src] - xyz[dst]).to(self.initial.dtype)
        length = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
        direction = offset / length.clamp_min(torch.finfo(offset.dtype).eps)
        scalar = self.initial.expand(len(xyz), -1)
        vector = scalar.new_zeros(len(xyz), self.initial.numel(), 3)
        for layer in self.layers:
            scalar, vector = layer(scalar, vector, src, dst, direction, length)
        return xyz, scalar, vector

    def score(self, encoded, a, b):
        """Return total cost and correction for each pair of local row indices."""
        xyz, scalar, vector = encoded
        offset = xyz[b] - xyz[a]
        distance = torch.linalg.vector_norm(offset, dim=-1)
        axis = offset / distance.clamp_min(torch.finfo(offset.dtype).eps)[:, None]
        axis = axis.to(vector.dtype)
        va, vb = vector[a], vector[b]
        pa = (va * axis[:, None]).sum(-1)
        pb = -(vb * axis[:, None]).sum(-1)
        features = torch.cat(
            (
                scalar[a] + scalar[b],
                (scalar[a] - scalar[b]).abs(),
                pa + pb,
                (pa - pb).abs(),
                (va * vb).sum(-1),
            ),
            dim=-1,
        )
        delta = self.bound * self.head(features).squeeze(-1).tanh()
        onset, slope, dead = self.gate
        positive = ((distance / onset).square()).tanh()
        negative = ((slope / self.bound) * (distance - dead).clamp_min(0)).tanh()
        correction = delta * torch.where(delta >= 0, positive, negative)
        return distance + correction, correction
