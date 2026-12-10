"""Local training of the joint-scene Transformer on a fixed pair of fragments."""

from __future__ import annotations

import csv
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .model_training import optimizer, parse_run, save_run, split_bodies


def load_scenes(folder, allowed):
    """Load train bodies only. Scene archives must use the six-channel node format."""
    keys = (
        "body",
        "frag",
        "anchor_id",
        "nodes",
        "nodes_id",
        "nodes_cab",
        "n_nodes",
        "pts",
        "n_pts",
        "ctx",
        "n_ctx",
        "brk",
    )
    parts = {k: [] for k in keys}
    body_ids = list(allowed)
    for file in sorted(folder.glob("*.npz")):
        with np.load(file, allow_pickle=False) as archive:
            keep = np.isin(archive["body"], body_ids)
            if not keep.any():
                continue
            for key in keys:
                parts[key].append(archive[key][keep])
    if not parts["body"]:
        raise ValueError(f"No training scenes under {folder}")
    data = {k: np.concatenate(v) for k, v in parts.items()}
    if data["nodes"].shape[-1] != 6:
        raise ValueError("Expected six node features per token")
    if np.any(data["n_nodes"] <= 0):
        raise ValueError("Each side must contain a skeleton node")
    return data


def to_tensors(data, device):
    tensors = {
        name: torch.as_tensor(data[name], dtype=torch.float32, device=device)
        for name in ("pts", "nodes", "ctx", "brk")
    }
    for name in ("n_pts", "n_nodes", "n_ctx"):
        tensors[name] = torch.as_tensor(data[name], dtype=torch.long, device=device)
    tensors["cab"] = torch.as_tensor(data["nodes_cab"], dtype=torch.float32, device=device)
    anchor = data["nodes_id"] == data["anchor_id"][:, :, None]
    tensors["anchor"] = torch.as_tensor(anchor, dtype=torch.float32, device=device)
    return tensors


def random_frames(n, gen, device, augment):
    """Draw one orthogonal frame per scene, shared by both fragments and the context."""
    if not augment:
        return torch.eye(3, device=device).expand(n, 3, 3)
    q, r = torch.linalg.qr(torch.randn(n, 3, 3, generator=gen, device=device))
    return q * torch.sign(torch.diagonal(r, dim1=1, dim2=2)).unsqueeze(1)


def fourier(x, bands):
    f = (2.0 ** torch.arange(bands, device=x.device)) * math.pi / 4
    a = x.unsqueeze(-1) * f
    return torch.cat([x, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], dim=-1)


def batch_tokens(t, idx, cfg, gen, train):
    """Use the heal midpoint as the origin and swap both feature and target sides together."""
    m, tr = cfg["model"], cfg["train"]
    dev, size = idx.device, len(idx)
    rot = random_frames(size, gen, dev, train or tr["eval_rotations"] > 1)
    swap = (
        torch.rand(size, generator=gen, device=dev) < 0.5
        if train
        else torch.zeros(size, dtype=torch.bool, device=dev)
    )
    order = torch.stack([swap.long(), 1 - swap.long()], dim=1)

    def take(key):
        return t[key][idx[:, None], order]

    pts, n_pts, nodes, n_nodes = map(take, ("pts", "n_pts", "nodes", "n_nodes"))
    cab, anchor, brk = map(take, ("cab", "anchor", "brk"))
    pm = torch.arange(pts.shape[2], device=dev) < n_pts.unsqueeze(-1)
    if train and tr["pts_per_side"] < pts.shape[2]:
        score = torch.rand(pm.shape, generator=gen, device=dev) + (~pm).float() * 2
        keep = score.argsort(dim=-1)[..., : tr["pts_per_side"]]
        pts = torch.gather(pts, 2, keep.unsqueeze(-1).expand(-1, -1, -1, pts.shape[-1]))
        pm = torch.gather(pm, 2, keep)
    limit = tr["nodes_per_side"]
    nodes, cab, anchor = nodes[:, :, :limit], cab[:, :, :limit], anchor[:, :, :limit]
    nm = torch.arange(nodes.shape[2], device=dev) < n_nodes.unsqueeze(-1)
    scale = m["scale_um"]
    rt = rot.transpose(1, 2).unsqueeze(1)
    xyz = pts[..., :3] @ rt
    normals, toward = pts[..., 3:6] @ rt, pts[..., 7:10] @ rt
    side = torch.tensor([1.0, -1.0], device=dev).view(1, 2, 1, 1)
    if train and tr["jitter_um"] > 0:
        xyz = xyz + torch.randn(xyz.shape, generator=gen, device=dev) * tr["jitter_um"]
    fp = torch.cat(
        [
            fourier(xyz / scale, m["fourier_bands"]),
            normals,
            pts[..., 6:7] / scale,
            toward,
            (normals * toward).sum(-1, keepdim=True),
            side.expand(size, 2, pts.shape[2], 1),
        ],
        dim=-1,
    )
    nxyz = nodes[..., :3] @ rt
    deg = nodes[..., 4]
    fn = torch.cat(
        [
            fourier(nxyz / scale, m["fourier_bands"]),
            nodes[..., 3:4] * 4 * float(m["use_radius"]),
            (deg == 1).float().unsqueeze(-1),
            (deg == 2).float().unsqueeze(-1),
            (deg >= 3).float().unsqueeze(-1),
            nodes[..., 5:6] / scale,
            anchor.unsqueeze(-1),
            side.expand(size, 2, nodes.shape[2], 1),
        ],
        dim=-1,
    )
    ctx = t["ctx"][idx, : tr["ctx_tokens"]]
    cm = torch.arange(ctx.shape[1], device=dev) < t["n_ctx"][idx].unsqueeze(-1)
    role = ctx[..., 3].long()
    role = torch.where(swap.unsqueeze(-1) & (role < 2), 1 - role, role)
    fc = torch.cat([(ctx[..., :3] @ rot.transpose(1, 2)) / 8.0, F.one_hot(role, 3).float()], dim=-1)
    brk_r = (brk.unsqueeze(2) @ rt).squeeze(2)
    return {
        "fp": fp,
        "pm": pm,
        "fn": fn,
        "nm": nm,
        "fc": fc,
        "cm": cm,
        "xyz": xyz,
        "nxyz": nxyz,
        "cab": cab,
        "brk": brk_r,
    }


class SiteNet(nn.Module):
    """Return masked surface and node logits of shape (batch, 2, tokens per side)."""

    def __init__(self, fp, fn, fc, m):
        super().__init__()
        width = m["width"]
        self.in_p, self.in_n, self.in_c = (
            nn.Sequential(nn.Linear(f, width), nn.GELU(), nn.Linear(width, width))
            for f in (fp, fn, fc)
        )
        layer = nn.TransformerEncoderLayer(
            width,
            m["heads"],
            4 * width,
            dropout=m["dropout"],
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(layer, m["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out_p, self.out_n = nn.Linear(width, 1), nn.Linear(width, 1)

    def forward(self, batch):
        pm, nm, cm = batch["pm"], batch["nm"], batch["cm"]
        hp = self.in_p(batch["fp"]).flatten(1, 2)
        hn = self.in_n(batch["fn"]).flatten(1, 2)
        hc = self.in_c(batch["fc"])
        mask = torch.cat([pm.flatten(1), nm.flatten(1), cm], dim=1)
        h = self.norm(self.enc(torch.cat([hp, hn, hc], dim=1), src_key_padding_mask=~mask))
        p, n, _ = h.split([hp.shape[1], hn.shape[1], hc.shape[1]], dim=1)
        return (
            self.out_p(p).reshape_as(pm).masked_fill(~pm, -1e4),
            self.out_n(n).reshape_as(nm).masked_fill(~nm, -1e4),
        )


def losses(lp, ln, b, cfg):
    """Surface cross-entropy and negative log probability of any acceptable node."""
    m = cfg["model"]
    d2 = ((b["xyz"] - b["brk"].unsqueeze(2)) ** 2).sum(-1).masked_fill(~b["pm"], 1e6)
    sigma = d2.amin(-1, keepdim=True).sqrt().clamp_min(m["sigma_um"])
    target = torch.softmax(-d2 / (2 * sigma**2), dim=-1)
    has_p = b["pm"].any(-1)
    surface = -(target * torch.log_softmax(lp, dim=-1)).sum(-1)
    surface = (surface * has_p).sum() / has_p.sum().clamp(min=1)
    pos = (b["cab"] <= m["site_tol_um"]) & b["nm"]
    has_n = pos.any(-1)
    logp = torch.log_softmax(ln, dim=-1)
    node = -torch.logsumexp(logp.masked_fill(~pos, -1e4), dim=-1)
    node = (node * has_n).sum() / has_n.sum().clamp(min=1)
    return surface, node


@torch.no_grad()
def predict(net, t, idx, cfg, gen):
    """Return per-side node indices for the node, surface and combined predictions."""
    tr, m = cfg["train"], cfg["model"]
    net.eval()
    predictions = []
    for j in idx.split(tr["eval_batch"]):
        sp, sn = 0, 0
        for _ in range(tr["eval_rotations"]):
            b = batch_tokens(t, j, cfg, gen, train=False)
            lp, ln = net(b)
            sp, sn = sp + torch.log_softmax(lp, -1), sn + torch.log_softmax(ln, -1)
        b = batch_tokens(t, j, dict(cfg, train=dict(tr, eval_rotations=1)), gen, train=False)
        prob = torch.softmax(sp / tr["eval_rotations"], dim=-1) * b["pm"]
        top = prob.argmax(-1, keepdim=True)
        xyz = b["xyz"]
        centre = torch.gather(xyz, 2, top.unsqueeze(-1).expand(-1, -1, -1, 3))
        weights = prob * (((xyz - centre) ** 2).sum(-1) <= m["refine_um"] ** 2)
        est = (weights.unsqueeze(-1) * xyz).sum(2) / weights.sum(-1, keepdim=True).clamp(min=1e-9)
        dn = ((b["nxyz"] - est.unsqueeze(2)) ** 2).sum(-1).masked_fill(~b["nm"], torch.inf)
        surf = dn.argmin(-1)
        node = sn.masked_fill(~b["nm"], -torch.inf).argmax(-1)
        both = torch.log_softmax(sn / tr["eval_rotations"], -1) - dn / (2 * m["blend_um"] ** 2)
        predictions.append(torch.stack([node, surf, both.argmax(-1)], dim=-1).cpu().numpy())
    return np.concatenate(predictions)


def write_predictions(path, data, held, predictions):
    fields = [
        "body",
        "split",
        "frag_a",
        "frag_b",
        "node_a",
        "node_b",
        "surf_a",
        "surf_b",
        "both_a",
        "both_b",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row, picks in zip(held, predictions, strict=True):
            ids = data["nodes_id"][row][np.arange(2)[:, None], picks]
            writer.writerow([data["body"][row], "train", *data["frag"][row], *ids.T.ravel()])


def train(args, cfg):
    tr, m = cfg["train"], cfg["model"]
    fit, held = split_bodies(args.split, cfg["kfold"], args.fold)
    data = load_scenes(args.data, fit | held)
    available = set(data["body"])
    fit, held = fit & available, held & available
    if not fit or not held:
        raise ValueError("Need scenes from both training and held-out groups")
    seed = cfg["kfold"]["seed"] + args.fold
    torch.manual_seed(seed)
    device = torch.device(args.device)
    gen = torch.Generator(device=device).manual_seed(seed)
    tensors = to_tensors(data, device)
    fit_idx = torch.tensor(np.flatnonzero(np.isin(data["body"], list(fit))), device=device)
    held_rows = np.flatnonzero(np.isin(data["body"], list(held)))
    held_idx = torch.tensor(held_rows, device=device)
    weights = torch.ones(len(fit_idx), device=device)
    probe = batch_tokens(tensors, fit_idx[:2], cfg, gen, train=True)
    net = SiteNet(probe["fp"].shape[-1], probe["fn"].shape[-1], probe["fc"].shape[-1], m).to(device)
    opt, sched = optimizer(net, tr, tr["steps"])
    log = []
    for step in range(tr["steps"]):
        net.train()
        pick = torch.multinomial(
            weights, tr["batch"], replacement=len(fit_idx) < tr["batch"], generator=gen
        )
        b = batch_tokens(tensors, fit_idx[pick], cfg, gen, train=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=tr["amp"] and device.type == "cuda",
        ):
            lp, ln = net(b)
        surface, nodes = losses(lp.float(), ln.float(), b, cfg)
        loss = m["surf_weight"] * surface + m["node_weight"] * nodes
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % tr["log_every"] == 0 or step == tr["steps"] - 1:
            log.append({"step": step, "surface_loss": surface.item(), "node_loss": nodes.item()})
    predictions = predict(net, tensors, held_idx, cfg, gen)
    save_run(args.output, net, cfg, args.fold, seed, fit, held, log, steps=tr["steps"])
    write_predictions(args.output / "pred_scenes.csv", data, held_rows, predictions)


if __name__ == "__main__":
    train(*parse_run(__doc__))
