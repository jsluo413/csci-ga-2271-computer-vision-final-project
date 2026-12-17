"""Classify attachment sites after removing cross-piece edges from an SWC forest.

The caller supplies one aligned mesh piece ID per SWC row. IDs are local
to a neuron. A negative ID denotes a node with no surface assignment.
"""

from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .skeleton_fragments import SkeletonFragments

KINDS = ("tip_tip", "one_tip", "neither", "isolated", "ambiguous")
KEY = ("piece_a", "piece_b", "node_a", "node_b", "gap_nodes", "pieces_at_gap")


def links(label, edges):
    """Rows (node_a, node_b, gap_nodes, pieces_at_gap): the graph goes from label[node_a] to label[node_b] != it,
    directly (gap_nodes 0) or through one connected set of gap nodes. A gap set touching k > 2 pieces gives a row
    per boundary pair in different pieces; a gap set touching only one piece is an excursion and gives none.
    """
    la, lb = label[edges[:, 0]], label[edges[:, 1]]
    direct = edges[(la >= 0) & (lb >= 0) & (la != lb)]
    rows = [(int(a), int(b), 0, 2) for a, b in direct]
    n = len(label)
    g = edges[(la < 0) & (lb < 0)]
    _, comp = connected_components(
        coo_matrix((np.ones(len(g)), (g[:, 0], g[:, 1])), shape=(n, n)), directed=False
    )
    size = np.bincount(comp[label < 0], minlength=comp.max() + 1)
    side = edges[(la >= 0) != (lb >= 0)]
    inside = np.where(label[side[:, 0]] >= 0, side[:, 0], side[:, 1])
    gap = np.where(label[side[:, 0]] >= 0, side[:, 1], side[:, 0])
    excursions = 0
    for c, group in pd.Series(inside).groupby(comp[gap]):
        nodes = np.unique(group.values)
        k = len(np.unique(label[nodes]))
        if k < 2:
            excursions += 1
            continue
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                if label[nodes[i]] != label[nodes[j]]:
                    rows.append((int(nodes[i]), int(nodes[j]), int(size[c]), k))
    return rows, excursions


def tree_path(parent, a, b):
    """Node indices from a to b along the SWC tree, or None if they lie in different trees."""
    up = [a]
    while parent[up[-1]] >= 0:
        up.append(parent[up[-1]])
    pos = {n: i for i, n in enumerate(up)}
    down = [b]
    while down[-1] not in pos and parent[down[-1]] >= 0:
        down.append(parent[down[-1]])
    if down[-1] not in pos:
        return None
    return up[: pos[down[-1]] + 1] + down[-2::-1]


def cut_degrees(f, pairs):
    """Cut all boundary edges at once. Keep excursions that return to the same piece."""
    cuts = set()
    ports = Counter()
    boundaries = {}
    for key in pairs:
        _, _, a, b, gap, _ = key
        if not (0 <= a < len(f.parent) and 0 <= b < len(f.parent)):
            raise ValueError("invalid SWC row")
        if gap:
            path = tree_path(f.parent, a, b)
            if not path or not 1 <= len(path) - 2 <= gap:
                raise ValueError("invalid path through unassigned nodes")
            # Multiple boundary pairs can refer to the same edge into a gap.
            edges = [(a, path[1]), (b, path[-2])]
            ports.update(edges)
            boundaries[key] = edges
        else:
            if f.parent[a] != b and f.parent[b] != a:
                raise ValueError("cached crossing is not an SWC edge")
            edges = [(a, b)]
        cuts.update(tuple(sorted(e)) for e in edges)
    degree = f.degree.copy()
    if cuts:
        degree -= np.bincount(np.array(list(cuts)).ravel(), minlength=len(degree))
    ambiguous = {
        k for k, edges in boundaries.items() if k[-1] > 2 or any(ports[e] > 1 for e in edges)
    }
    return degree, ambiguous


def kind(a, b):
    if min(a, b) == 0:
        return "isolated"
    return ("neither", "one_tip", "tip_tip")[int(a == 1) + int(b == 1)]


def audit(forest: SkeletonFragments, pieces) -> list[dict]:
    """Return one record per crossing, in SWC row coordinates, without modifying the forest."""
    labels = np.asarray(pieces)
    if labels.shape != forest.parent.shape or labels.dtype.kind not in "iu":
        raise ValueError("Expected an integer piece ID for each SWC row")
    rows, _ = links(labels, np.column_stack(forest.edges()))
    pairs = []
    for a, b, gap, count in rows:
        if labels[a] > labels[b]:
            a, b = b, a
        pairs.append((int(labels[a]), int(labels[b]), a, b, gap, count))
    degree, ambiguous = cut_degrees(forest, pairs)
    result = []
    for number, key in enumerate(sorted(pairs), start=1):
        a, b = key[2:4]
        result.append(
            dict(
                zip(KEY, key),
                number=number,
                degree_a=int(degree[a]),
                degree_b=int(degree[b]),
                kind="ambiguous" if key in ambiguous else kind(degree[a], degree[b]),
            )
        )
    return result


def summary(rows):
    """Count edge types separately for direct edges and paths through unassigned nodes."""
    df = pd.DataFrame(rows, columns=["kind", "gap_nodes", "degree_a", "degree_b"])
    direct = df.gap_nodes == 0
    totals = []
    for name, group in (("direct", df[direct]), ("via_gap", df[~direct])):
        counts = Counter(group.kind)
        any_tip = (group.degree_a == 1) | (group.degree_b == 1)
        totals.append(
            dict(
                group=name,
                crossings=len(group),
                **{k: counts[k] for k in KINDS},
                at_least_one_tip=int((any_tip & (group.kind != "ambiguous")).sum()),
            )
        )
    return pd.DataFrame(totals).set_index("group")
