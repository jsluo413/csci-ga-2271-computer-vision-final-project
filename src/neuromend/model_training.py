"""Fold assignment and local training arguments shared by the two model families."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def split_bodies(split_csv, kfold, fold):
    """Deal whole groups from the train partition into folds. Return fit and held-out IDs."""
    groups = {}
    partitions = {}
    seen = set()
    with Path(split_csv).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            body, group, split = int(row["body"]), row["group"], row["split"]
            if body in seen:
                raise ValueError(f"Repeated body in the split table: {body}")
            seen.add(body)
            if not group or partitions.setdefault(group, split) != split:
                raise ValueError(f"Missing or overlapping split group: {group!r}")
            if split == "train":
                groups.setdefault(group, set()).add(body)
    n = kfold["folds"]
    if not 0 <= fold < n or not 2 <= n <= len(groups):
        raise ValueError(f"Cannot use fold {fold} of {n} with {len(groups)} training groups")
    shuffled = np.random.default_rng(kfold["seed"]).permutation(sorted(groups))
    held = set().union(*(groups[g] for g in shuffled[fold::n]))
    return set().union(*groups.values()) - held, held


def parse_run(description, with_rung=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--steps", type=int, help="Override the training budget for a dry run")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    if with_rung:
        parser.add_argument("--rung", choices=("S1", "S1r"), required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    if cfg["train"]["steps"] < 1:
        parser.error("steps must be positive")
    if args.output.exists():
        parser.error(f"Use a new output directory: {args.output}")
    return args, cfg


def optimizer(net, options, steps):
    opt = torch.optim.AdamW(
        net.parameters(), lr=options["lr"], weight_decay=options["weight_decay"]
    )
    if steps <= 20:
        return opt, torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=steps)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=options["lr"], total_steps=steps, pct_start=0.05
    )
    return opt, scheduler


def save_run(directory, net, cfg, fold, seed, train, held, log, **extra):
    """Write weights, fold membership, active settings and training history."""
    directory.mkdir(parents=True)
    torch.save(net.state_dict(), directory / "model.pt")
    summary = dict(
        config=cfg,
        fold=fold,
        seed=seed,
        train=sorted(map(int, train)),
        held_out=sorted(map(int, held)),
        **extra,
    )
    (directory / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (directory / "log.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=log[0])
        writer.writeheader()
        writer.writerows(log)
