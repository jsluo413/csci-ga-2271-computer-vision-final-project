import numpy as np
from itertools import combinations
import networkx as nx


def compare(a, b, cfg):
    """Check both directions. Bounding balls contain every vertex of the two original crops."""
    distance = np.linalg.norm([a.x - b.x, a.y - b.y, a.z - b.z])
    ratio = max(a.rms_um, b.rms_um) / min(a.rms_um, b.rms_um)
    clearance = min(m.low_um - q.bottom_um for q, m in ((a, b), (b, a)))
    clearance = min(clearance, a.top_um - b.high_um, b.top_um - a.high_um)
    reason = "eligible"
    if a.source != b.source:
        reason = "different_source"
    elif distance <= a.extent_um + b.extent_um:
        reason = "overlap"
    elif clearance < cfg["clearance_um"]:
        reason = "clearance"
    elif ratio > cfg["max_ratio"]:
        reason = "radius_ratio"
    return dict(
        body=a.body,
        group=a.group,
        part=a.part,
        first=a.key,
        second=b.key,
        distance_um=distance,
        clearance_um=clearance,
        ratio=ratio,
        strict=ratio <= cfg["strict_ratio"],
        reason=reason,
    )


def match(sites, cfg):
    """Maximize distinct sites first and minimize the sum of log radius ratios second."""
    for body, tab in sites[sites.reason.eq("ok")].groupby("body"):
        if tab.part.nunique() != 1 or tab.group.nunique() != 1 or not tab.key.is_unique:
            raise ValueError(f"Inconsistent body {body}")
        options = [compare(a, b, cfg) for a, b in combinations(tab.itertuples(), 2)]
        graph = nx.Graph()
        for row in options:
            if row["reason"] == "eligible":
                graph.add_edge(row["first"], row["second"], weight=-float(np.log(row["ratio"])))
        chosen = {frozenset(pair) for pair in nx.max_weight_matching(graph, maxcardinality=True)}
        for r in options:
            if frozenset((r["first"], r["second"])) in chosen:
                r["reason"] = "selected"
            yield r
