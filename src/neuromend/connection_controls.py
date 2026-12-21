import numpy as np
from numpy.linalg import norm
from itertools import combinations


def match_blocks(events, cfg, separation):
    """One positive per proposal. Use all four ends once on each side of the comparison."""
    pool = {}
    for e in events:
        if e["family"] not in ("local", "slab"):
            continue
        for r in e["candidates"]:
            if r["y_edge"] != 1:
                continue
            q = np.asarray(r["centers"])
            d = q[1] - q[0]
            gap = norm(d)
            if gap == 0:
                continue
            tag = (e["body"], e["proposal"])
            error = max(r["error_um"])
            if tag not in pool or pool[tag]["error"] > error:
                pool[tag] = dict(
                    body=e["body"],
                    part=e["part"],
                    family=e["family"],
                    mode=e["mode"],
                    source=e["source_piece"],
                    proposal=e["proposal"],
                    key=e["key"],
                    slot=r["slot"],
                    origin=np.asarray(e["origin_um"]),
                    gap=gap,
                    unit=d / gap,
                    error=error,
                    centers=q,
                )
    options = []
    for a, b in combinations(pool.values(), 2):
        if any(a[k] != b[k] for k in ["body", "source", "family", "mode", "part"]):
            continue
        cos = float(a["unit"] @ b["unit"])
        ratio = max(a["gap"], b["gap"]) / min(a["gap"], b["gap"])
        if abs(cos) < cfg["min_axis_cos"] or ratio > cfg["max_gap_ratio"]:
            continue
        distance = norm(a["origin"] - b["origin"])
        if distance <= separation:
            continue
        options.append((abs(cos), ratio, distance, a, b, cos < 0))
    used = set()
    for cos, ratio, distance, a, b, reverse in sorted(options, key=lambda x: (-x[0], x[1])):
        if a["key"] in used or b["key"] in used:
            continue
        used.update([a["key"], b["key"]])
        sides = np.stack([a["centers"], b["centers"]])
        offsets = (sides - sides.mean(1, keepdims=True))[:, 0]
        yield dict(
            body=a["body"],
            part=a["part"],
            family=a["family"],
            mode=a["mode"],
            first=a["key"],
            second=b["key"],
            slot_a=a["slot"],
            slot_b=b["slot"],
            reverse=int(reverse),
            cosine=cos,
            gap_ratio=ratio,
            distance_um=distance,
            **{
                f"{var}_{axis}": v for var, vec in zip("ab", offsets) for axis, v in zip("xyz", vec)
            },
        )
