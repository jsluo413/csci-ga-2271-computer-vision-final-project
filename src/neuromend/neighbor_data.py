"""Read paired scenes. Numpy only. XYZ already has the per-side centering."""

import json
from pathlib import Path

import numpy as np


def crossed_inputs(sites, graph):
    """Return [query, middle source, ...]. Each scene is independent inside Reconnector.

    Exactly one visible position per piece. For each candidate endpoint the other
    two pieces are its partner (excluded) and the remaining context piece. Repeated positions send a single message using their first occurrence.
    """
    if len(sites) != 2 or graph["cross"] < 1:
        raise ValueError("Expected two sites and a cross-fragment neighborhood")
    pairs = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
    rep = np.unique(pairs.ravel(), return_index=True)[1]
    nb = np.full((pairs.size, graph["same"] + graph["cross"]), -1, dtype=np.int64)
    for i, pair in enumerate(pairs):
        (other,) = set(range(3)) - set(pair)
        nb[2 * i : 2 * i + 2, graph["same"]] = rep[other]
    rows = []
    centers = []
    for q in sites:
        p = np.vstack((q["centers"], np.zeros(3)))
        if np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=-1).max() > graph["radius_um"]:
            raise ValueError("Third piece outside the context radius")
        centers.append(p[pairs])
        row = []
        for m in sites:
            sides = np.concatenate((q["query"], m["middle"][:, None]), axis=1)
            row.append(sides[:, pairs].transpose(1, 0, 2, 3, 4))
        rows.append(row)
    x = dict(
        xyz=np.asarray(rows),
        centers=np.repeat(np.asarray(centers, np.float32)[:, None], 2, axis=1),
        pieces=np.tile(pairs, (2, 2, 1, 1)),
        nb=np.tile(nb, (2, 2, 1, 1)),
    )
    # Only the outer query has cut evidence. Synthetic context edges stay unknown.
    edge = np.full((2, 2, len(pairs)), -1, dtype=np.int8)
    edge[:, :, 0] = [[0, 1], [1, 0]]
    return x, dict(y_edge=edge, edge_mask=edge >= 0)


def load_block(root, record):
    """Read one row of blocks.csv (itertuples). The first two axes are audit axes only.

    xyz is [2,2,3,R,2,P,3]. xyz[i,j,:,r], centers[i,j], pieces[i,j] and nb[i,j]
    are exactly the four Reconnector arguments. The query is candidate 0 in each
    scene. No metadata, reference paths, masks or row/column numbers go to the model.
    """
    root = Path(root)
    if record.first == record.second:
        raise ValueError("Cannot cross a site with itself")
    sites = []
    for name in (record.first, record.second):
        body, p = name.split("_")
        if not body.isdigit() or body != str(record.body) or not p.isdigit():
            raise ValueError("Unexpected key or cross-neuron control")
        with np.load(root / "inputs" / f"{name}.npz") as z:
            sites.append(dict(z))
    return crossed_inputs(sites, json.loads((root / "graph.json").read_text()))
