import numpy as np


def check_config(cfg, base, cohort):
    ids = cfg["bodies"]
    allowed = set(cohort.index[(cohort.arm == "explore") & (cohort.split == "train")])
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= allowed.intersection(base["bodies"]):
        raise ValueError("train exploration bodies only")
    s = cfg["screen"]
    lo, hi = s["arc_um"]
    values = [
        lo,
        hi,
        cfg["narrow_um"],
        cfg["inset_um"],
        *cfg["sweep_um"],
        s["max_ratio"],
        s["min_length_um"],
        s["direction_um"],
        s["separation_um"],
        s["secondary_um"],
        s["secondary_clearance_um"],
        s["min_nodes"],
        s["per_kind"],
    ]
    if not np.isfinite(values).all() or min(values) <= 0 or lo > hi or s["max_ratio"] <= 1:
        raise ValueError("Invalid competition settings")
    minimum = s["min_angle_gain_deg"]
    if (
        (minimum is not None and not 0 <= minimum <= 180)
        or s["min_nodes"] < 2
        or not isinstance(s["per_kind"], int)
    ):
        raise ValueError("Invalid screening parameters")
    if "fixed_widths_um" in cfg:
        widths = cfg["fixed_widths_um"]
        if (
            set(widths) != {"narrow", "moderate", "wide"}
            or s["partner"]
            or not 0 < widths["narrow"] < widths["moderate"] < widths["wide"] < s["min_chord_um"]
            or not 0 < s["rival_split_um"] < s["min_chord_um"]
        ):
            raise ValueError("Invalid fixed-scale competition controls")


def variants(site, cfg):
    if "fixed_widths_um" in cfg:
        for name, width in cfg["fixed_widths_um"].items():
            yield name, float(width), False
        return
    widths = [("narrow", cfg["narrow_um"]), ("wide", site["ref_um"] - 2 * cfg["inset_um"])]
    if cfg["match_rival_width"]:
        widths.insert(1, ("matched", site["other_um"]))
    widths.extend((f"sweep{i}", w) for i, w in enumerate(cfg["sweep_um"]))
    for name, width in widths:
        yield name, float(width), False
        if site["second"]:
            yield "partner_" + name, float(width), True
