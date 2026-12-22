import json
from pathlib import Path
import numpy as np


def load_event(root, key):
    """One complete proposal set. Pair-centered XYZ and visible anchors only in inputs."""
    body = key.split("_")[0]
    if not body.isdigit():
        raise ValueError("Invalid event key")
    prefix = Path(root) / "bodies" / body
    with prefix.with_suffix(".jsonl").open() as stream:
        event = next((e for e in map(json.loads, stream) if e["key"] == key), None)
    if event is None:
        raise KeyError(key)
    pc = np.load(prefix.with_suffix(".npy"), mmap_mode="r")
    return event_arrays(event, pc)


def event_arrays(event, pc):
    """Same V1 interface for callers streaming one body's JSONL and mapped clouds."""
    rows = event["candidates"]
    ids = [i for i, r in enumerate(rows) if "slot" in r]
    pos = {i: j for j, i in enumerate(ids)}
    valid = [rows[i] for i in ids]
    slots = np.array([r["slot"] for r in valid], int)
    centers = np.array([r["centers"] for r in valid], float).reshape(-1, 2, 3)
    pieces = np.array([r["pieces"] for r in valid], int).reshape(-1, 2)
    # No absolute crop origin or mesh creation order. Preserve inter-site offsets
    # and within-event component equality, including across competing candidates.
    ids_by_piece = {}
    remapped = [ids_by_piece.setdefault(p, len(ids_by_piece)) for p in pieces.ravel()]
    inputs = dict(
        xyz=pc[slots],
        centers=centers - centers[0, 0] if len(centers) else centers,
        pieces=np.asarray(remapped, int).reshape(-1, 2),
    )
    y = np.array([r["y_edge"] for r in valid], np.int8)
    partner = np.array([r["y_pair"] for r in valid], np.int8)
    targets = np.zeros_like(centers)
    for j, r in enumerate(valid):
        if r["site_mask"]:
            targets[j] = np.asarray(r["points_um"]) - centers[j]
    labels = dict(
        y_edge=y,
        target=np.asarray([r.get("target", -1) for r in valid], dtype=int),
        kind=np.asarray([r.get("label", "unknown") for r in valid], dtype=str),
        edge_mask=y >= 0,
        y_pair=partner,
        pair_mask=partner >= 0,
        delta=targets,
        site_mask=np.repeat((y == 1)[:, None], 2, axis=1),
        rank=np.array([(pos[i], pos[j]) for i, j in event["rank"]], int).reshape(-1, 2),
    )
    return inputs, labels
