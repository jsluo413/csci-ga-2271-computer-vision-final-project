"""Shared local point encoder, optional graph attention and undirected decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .reconnect_ranking import rank_terms


class SurfaceEncoder(nn.Module):
    """PointNet mean/max features of one centered patch, preserving physical scale."""

    def __init__(self, cfg):
        super().__init__()
        dims = [3, *cfg["encoder"]]
        self.scale = cfg["point_scale"]
        self.point = nn.Sequential(
            *(layer for a, b in zip(dims, dims[1:]) for layer in (nn.Linear(a, b), nn.ReLU()))
        )
        self.pool = nn.Sequential(nn.Linear(2 * dims[-1], cfg["width"]), nn.LayerNorm(cfg["width"]))

    def forward(self, xyz):
        h = self.point(xyz * self.scale)
        return self.pool(torch.cat((h.mean(-2), h.max(-2).values), -1))


class SceneAttention(nn.Module):
    """Single-hop multihead attention. Masked keys never contribute, even for isolated queries."""

    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        self.relation = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, 2 * width))
        self.merge = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width)
        )

    def forward(self, h, centers, pieces, nb, *, mask_shape):
        # No candidate ID, component ID or number of points is an input feature.
        ok = nb >= 0
        idx = nb.clamp_min(0)
        same = (pieces[idx] == pieces[:, None]).unsqueeze(-1)
        r = torch.cat((centers[idx] - centers[:, None], same), -1)
        kv = self.relation(r)
        if not mask_shape:
            kv = kv + self.key_value(h)[idx]
        n, d = h.shape
        size = d // self.heads
        k, v = kv.view(n, nb.shape[1], 2, self.heads, size).unbind(2)
        q = self.query(h).view(n, 1, self.heads, size)
        logits = (q * k).sum(-1).float() * size**-0.5
        logits = logits.masked_fill(~ok[..., None], torch.finfo(logits.dtype).min)
        alpha = logits.softmax(dim=1) * ok[..., None]
        message = (alpha[..., None].to(v.dtype) * v).sum(1).reshape(n, d)
        z = h + self.merge(message)
        return z + self.ff(z)


class Reconnector(nn.Module):
    def __init__(self, mode, cfg):
        super().__init__()
        if mode not in ("local", "context", "geometry", "displacement"):
            raise ValueError(mode)
        self.mode = mode
        self.offset_scale = cfg["offset_scale_um"]
        d = cfg["width"]
        self.encoder = None if mode == "displacement" else SurfaceEncoder(cfg)
        # Construct the common layers first for matched initialization across arms.
        self.decode = nn.Sequential(
            nn.Linear(2 * d + 4, 2 * d), nn.SiLU(), nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 4)
        )
        self.attention = (
            SceneAttention(d, cfg["heads"]) if mode in ("geometry", "context") else None
        )
        self.width = d

    def forward(self, xyz, centers, pieces, nb, mask_shape=False):
        """xyz [K,2,P,3] is side-centered. nb indexes flattened candidate sides."""
        if self.encoder is None:
            h = centers.new_zeros(len(centers), 2, self.width)
        else:
            h = self.encoder(xyz)
        if self.attention is not None:
            z = self.attention(
                h.flatten(0, 1),
                centers.reshape(-1, 3),
                pieces.flatten(),
                nb,
                mask_shape=mask_shape or self.mode == "geometry",
            )
            h = z.view_as(h)
        delta = centers.flip(1) - centers
        dist = delta.norm(dim=-1, keepdim=True)
        pred = self.decode(torch.cat((h, h.flip(1), delta, dist), -1)).float()
        return pred[..., 0].mean(1), self.offset_scale * pred[..., 1:]


def objective(score, delta, batch, cfg):
    """Per-body weighting and missing-label masks are folded into the three weight arrays."""
    target, site = batch["labels"], batch["delta"]
    link = F.binary_cross_entropy_with_logits(score, target.clamp_min(0), reduction="none")
    location = (delta - site).norm(dim=-1)
    ranking, balanced = rank_terms(score, batch, cfg)
    share = cfg.get("site_rank", {}).get("share", 0.0)
    if share:
        ranking = (1 - share) * ranking + share * balanced
    losses = (
        torch.stack([(link * batch["w_edge"]).sum(), (location * batch["w_site"]).sum(), ranking])
        / batch["events"]
    )
    total = losses[0] + cfg["lambda_site"] * losses[1] + cfg["lambda_rank"] * losses[2]
    return total, losses.detach()
