import numpy as np
import torch
from torch.nn import functional as F
from .neighbor_data import load_block
from .reconnect_data import rotations


class Blocks:
    def __init__(self, root, table, device, tc):
        self.table = table.reset_index(drop=True)
        self.device = device
        self.size = min(tc["batch_events"] // 4, tc["batch_edges"] // 12)
        if self.size < 1:
            raise ValueError("Batch too small for a block")
        for i, row in enumerate(table.itertuples()):
            x, y = load_block(root, row)
            values = dict(**x, target=y["y_edge"][:, :, 0].astype(np.float32))
            if not i:
                self.data = {
                    k: np.empty((len(table), *v.shape), dtype=v.dtype) for k, v in values.items()
                }
            for k, v in values.items():
                self.data[k][i] = v
        self.data = {k: torch.as_tensor(v, device=device) for k, v in self.data.items()}
        count = table.groupby("body").body.transform("size").to_numpy()
        self.weight = torch.as_tensor(
            len(table) / (table.body.nunique() * count), dtype=torch.float32, device=device
        )
        self.draws = self.data["xyz"].shape[4]

    def batches(self, rng=None):
        order = np.arange(len(self.table))
        if rng is not None:
            rng.shuffle(order)
        for start in range(0, len(order), self.size):
            yield torch.as_tensor(order[start : start + self.size], device=self.device)

    def inputs(self, ids, repeat, rotate=None):
        """Each 2x2 block shares one rotation and one repeat, including at training time."""
        n = len(ids)
        d = self.data
        xyz = d["xyz"].movedim(4, 1)[ids, repeat]
        centers, pieces = d["centers"][ids], d["pieces"][ids]
        if rotate is not None:

            def apply(x):
                return torch.bmm(x.reshape(n, -1, 3), rotate).reshape_as(x)

            xyz, centers = apply(xyz), apply(centers)
        nb = d["nb"][ids].reshape(n * 4, 6, -1)
        start = torch.arange(n * 4, device=self.device)[:, None, None] * 6
        nb = torch.where(nb < 0, nb, nb + start)
        return (
            xyz.reshape(n * 12, 2, -1, 3),
            centers.reshape(n * 12, 2, 3),
            pieces.reshape(n * 12, 2),
            nb.flatten(0, 1),
        )


@torch.no_grad()
def predict(model, data, mask=False):
    model.eval()
    outputs = []
    for ids in data.batches():
        draws = []
        for r in range(data.draws):
            logits, _ = model(*data.inputs(ids, r), mask_shape=mask)
            draws.append(logits.view(-1, 2, 2, 3)[..., 0])
        outputs.append(torch.stack(draws, dim=-1))
    scores = torch.cat(outputs).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite query scores")
    return scores


def train(model, data, seed, tc):
    """One BCE per known query. No localization, global graph, or cross-scene loss."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    history = []
    for epoch in range(tc["epochs"]):
        model.train()
        losses = []
        for ids in data.batches(rng):
            repeat = torch.as_tensor(rng.integers(data.draws, size=len(ids)), device=data.device)
            rot = (
                torch.as_tensor(rotations(len(ids), rng), device=data.device)
                if tc["rotate"]
                else None
            )
            opt.zero_grad(set_to_none=True)
            pred, _ = model(*data.inputs(ids, repeat, rot))
            logits = pred.view(-1, 2, 2, 3)[..., 0]
            bce = F.binary_cross_entropy_with_logits(
                logits, data.data["target"][ids], reduction="none"
            )
            loss = (bce.mean((1, 2)) * data.weight[ids]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["clip"])
            opt.step()
            losses.append(loss.detach() * len(ids))
        scheduler.step()
        value = float(torch.stack(losses).sum() / len(data.table))
        if not np.isfinite(value):
            raise ValueError("Nonfinite loss")
        history.append(dict(epoch=epoch + 1, seed=seed, mode=model.mode, bce=value))
    return history
