"""Evaluate saved bridges against labeled synthetic paths after prediction."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

norm = np.linalg.norm


def ordered(added, owner, pair):
    """Orient by piece; the order in which navis returned a link is immaterial."""
    a, b = pair
    return [
        (int(u), int(v)) if owner[u] == a else (int(v), int(u))
        for u, v in added
        if {owner[u], owner[v]} == {a, b}
    ]


def cable_graph(x, edges):
    a, b = edges.T
    w = norm(x[a] - x[b], axis=1)
    return csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(len(x), len(x)))


def assess(g, d, added, graph, cfg):
    """Nearest node on the correct piece defines a proxy. Retain distances, not just pass/fail."""
    x, owners, comp, ids = (d[k] for k in ("xyz", "piece", "comp", "ids"))
    uv = g["pieces"]
    pts = np.asarray(g["points_um"])
    links = ordered(added, owners, uv)
    sides = [np.flatnonzero(owners == u) for u in uv]
    r = {
        "group": g["id"],
        "piece_a": uv[0],
        "piece_b": uv[1],
        "vertices_a": d["sizes"][uv[0]],
        "vertices_b": d["sizes"][uv[1]],
        "nodes_a": len(sides[0]),
        "nodes_b": len(sides[1]),
        "ref_gap_um": float(norm(pts[0] - pts[1])),
        "pair_present": bool(links),
        "covered": False,
        "site": False,
        "exact": False,
        "near": False,
        "window": False,
        "ambiguous": False,
    }
    if not all(len(z) for z in sides):
        return dict(r, status="no_skeleton")
    if any(len(np.unique(comp[z])) > 1 for z in sides):
        return dict(r, status="split_skeleton", ambiguous=True)
    q = np.array([z[norm(x[z] - point, axis=1).argmin()] for z, point in zip(sides, pts)])
    diff = norm(x[q] - pts, axis=1)
    r.update(
        snap_a_um=diff[0],
        snap_b_um=diff[1],
        ref_a=ids[q[0]],
        ref_b=ids[q[1]],
        snap_gap_um=norm(x[q[0]] - x[q[1]]),
        near=bool(diff.max() <= cfg["window_um"]),
    )
    if diff.max() > cfg["map_limit_um"]:
        return dict(r, status="far_reference")
    r["covered"] = True
    if not links:
        return dict(r, status="missing_pair")
    if len(links) != 1:
        raise ValueError("Multiple links for one pair of connected skeletons")
    edge = np.asarray(links[0])
    error = norm(x[edge] - pts, axis=1)
    errors = np.array([dijkstra(graph, indices=int(a))[int(b)] for a, b in zip(q, edge)])
    if not np.isfinite(errors).all():
        raise ValueError("Unreachable attached node")
    r.update(
        chosen_a=ids[edge[0]],
        chosen_b=ids[edge[1]],
        cable_a_um=errors[0],
        cable_b_um=errors[1],
        max_cable_um=errors.max(),
        offset_a_um=error[0],
        offset_b_um=error[1],
        max_offset_um=error.max(),
        chosen_um=norm(x[edge[0]] - x[edge[1]]),
        window=bool(error.max() <= cfg["window_um"]),
        exact=bool(np.array_equal(q, edge)),
        site=bool(errors.max() <= cfg["cable_um"]),
    )
    r["status"] = "within_tolerance" if r["site"] else "wrong_site"
    return r


def chain_info(g, h, d, added):
    one, two = set(g["pieces"]), set(h["pieces"])
    if len(one | two) != 3 or len(one & two) != 1:
        raise ValueError("Not a chain")
    (b,) = one & two
    a, c = sorted(one ^ two)
    ac = ordered(added, d["piece"], (a, c))
    visible = all(np.any(d["piece"] == p) for p in (a, b, c))
    return {
        "middle": b,
        "middle_vertices": d["sizes"][b],
        "middle_nodes": int((d["piece"] == b).sum()),
        "outer_a": a,
        "outer_c": c,
        "all_present": visible,
        "ac": bool(ac),
        "bypass": bool(ac and visible),
        "ac_a": d["ids"][ac[0][0]] if ac else None,
        "ac_c": d["ids"][ac[0][1]] if ac else None,
    }


def audit_one(row, cfg, root):
    prefix = {
        k: row[k] for k in ("batch", "key", "body", "mode", "site", "hard", "reversal", "control")
    }
    key = row["key"]
    if not key or key != Path(key).name or key in {".", ".."}:
        raise ValueError("Expected a local event key")
    ref = json.loads((Path(cfg["inputs"][row["batch"]]) / "reference" / f"{key}.json").read_text())
    if ref.get("key", key) != key or int(ref.get("body", row["body"])) != int(row["body"]):
        raise ValueError("Mismatched event")
    with np.load(root / "predictions" / f"{key}.npz") as f:
        d = dict(f)
    added = np.load(root / "predictions" / f"{key}.added.npy")
    if not np.array_equal(d["sizes"], ref["vertices"]):
        raise ValueError("Piece ids changed")
    if len(added) != int(d["comp"].max()):
        raise ValueError("Healing incomplete")
    graph = cable_graph(d["xyz"], d["edges"])
    audit = ref.get("audit", {})
    targets = audit.get("group_ids", [])
    valid = {g["id"]: g for g in ref["groups"] if g["reason"] == "usable"}
    mult = Counter(tuple(sorted(g["pieces"])) for g in valid.values())
    scored = {}
    for j, g in valid.items():
        data = assess(g, d, added, graph, cfg)
        scored[j] = dict(prefix)
        scored[j]["location"] = scored[j].pop("site")
        scored[j].update(
            data,
            primary=bool(targets and j == targets[0]),
            repeated_pair=mult[tuple(sorted(g["pieces"]))] > 1,
        )
    event = dict(
        prefix,
        usable=len(valid),
        unknown=len(ref["groups"]) - len(valid),
        added=len(added),
        exact_split=audit.get("exact_split", False),
    )
    if targets:
        primary = scored[targets[0]]
        event.update(
            {k: v for k, v in primary.items() if k not in event and k not in ["site", "location"]}
        )
        event["site_hit"] = primary["site"]
        event["whole_hit"] = all(scored[j]["site"] for j in targets)
        event["secondary_hit"] = scored[targets[1]]["site"] if len(targets) == 2 else None
        event["secondary_status"] = scored[targets[1]]["status"] if len(targets) == 2 else None
        event.update(
            rival_gap_um=audit.get("rival_um"), mesh_reference_um=audit.get("min_reference_um")
        )
        rivals = ordered(added, d["piece"], audit["rival_pieces"])
        if rivals:
            x = d["xyz"]
            foil = np.array(ref["anchors_um"])
            event["rival_offset_um"] = min(
                norm(x[list(link)] - p, axis=1).max() for link in rivals for p in (foil, foil[::-1])
            )
            event["rival_window"] = bool(event["rival_offset_um"] <= cfg["window_um"])
    chains = []
    for chain in ref.get("chains", []) + ([{"groups": targets}] if len(targets) == 2 else []):
        j, k = chain["groups"]
        info = chain_info(valid[j], valid[k], d, added)
        if chain.get("middle", info["middle"]) != info["middle"]:
            raise ValueError("Invalid middle block")
        info.update(
            first=j,
            second=k,
            both_pairs=scored[j]["pair_present"] and scored[k]["pair_present"],
            both_sites=scored[j]["site"] and scored[k]["site"],
        )
        chains.append(dict(prefix, **info))
        if targets:
            event.update(info)
            if info["bypass"] and event["status"] == "missing_pair":
                event["status"] = "skip_middle"
    return event, list(scored.values()), chains


def evaluate(root, cfg, output=None):
    """Read a saved run and write one table per unit of analysis."""
    root = Path(root)
    output = root if output is None else Path(output)
    events, groups, chains = [], [], []
    rows = pd.read_csv(root / "events.csv", dtype={"body": str, "site": str}, keep_default_na=False)
    if not rows.key.is_unique:
        raise ValueError("Duplicate event key")
    for row in rows.to_dict("records"):
        if not row["available"]:
            continue
        event, pairs, triples = audit_one(row, cfg, root)
        events.append(event)
        groups.extend(pairs)
        chains.extend(triples)
    df = pd.DataFrame(events)
    g = pd.DataFrame(groups)
    ch = pd.DataFrame(chains)

    pairs = []
    lookup = {r["key"]: r for r in events}
    for event in events:
        if not event["hard"]:
            continue
        ctrl = lookup.get(event["control"])
        if ctrl is None or ctrl["hard"]:
            raise ValueError("Missing narrow control")
        if (event["body"], event["site"], event["mode"].startswith("partner_")) != (
            ctrl["body"],
            ctrl["site"],
            ctrl["mode"].startswith("partner_"),
        ):
            raise ValueError("Unpaired control")
        if not (event["exact_split"] and ctrl["exact_split"]):
            raise ValueError("Unverifiable hard/control split")
        pairs.append(
            dict(
                event,
                **{
                    "control_" + k: ctrl.get(k)
                    for k in (
                        "status",
                        "whole_hit",
                        "exact",
                        "max_cable_um",
                        "max_offset_um",
                        "chosen_um",
                        "snap_gap_um",
                        "window",
                        "secondary_hit",
                        "ac",
                        "near",
                        "site_hit",
                    )
                },
            )
        )
    report_columns = [
        "key",
        "control_status",
        "status",
        "near",
        "max_cable_um",
        "secondary_hit",
        "bypass",
    ]
    if pairs:
        pairs = pd.DataFrame(pairs)
        if "bypass" not in pairs:
            pairs["bypass"] = pd.NA
        if not set(report_columns) <= set(pairs):
            raise ValueError("Incomplete paired scores")
    else:
        pairs = pd.DataFrame(columns=report_columns)

    if g.empty:
        g = pd.DataFrame(
            columns=[
                "batch",
                "mode",
                "key",
                "group",
                "pair_present",
                "near",
                "covered",
                "site",
                "exact",
                "window",
                "repeated_pair",
            ]
        )
    if ch.empty:
        ch = pd.DataFrame(columns=["batch", "mode", "key", "first", "second", "middle", "bypass"])
    if df.empty:
        df = pd.DataFrame(columns=["batch", "mode", "key", "usable", "unknown", "added"])
    summary = g.groupby(["batch", "mode"]).agg(
        usable=("key", "size"),
        piece_pair=("pair_present", "sum"),
        close_nodes=("near", "sum"),
        mapped=("covered", "sum"),
        within_cable=("site", "sum"),
        nearest_ids=("exact", "sum"),
        within_window=("window", "sum"),
        repeated=("repeated_pair", "sum"),
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("scored_events", df), ("groups", g), ("chains", ch), ("paired", pairs)]:
        table.to_csv(output / (name + ".csv"), index=False)
    summary.to_csv(output / "by_mode.csv")
    return summary
