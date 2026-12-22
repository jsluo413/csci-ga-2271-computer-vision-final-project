import numpy as np
import pandas as pd


def read_csv(path, **kwargs):
    return pd.read_csv(path, dtype={"body": str}, **kwargs)


def choose(c, opt, pop, seed_ids):
    a = pd.concat(
        [
            read_csv(c["out"] / s / "audit.csv", usecols=["body", "nsk", "union"])
            for s in ("base", "more")
        ]
    ).set_index("body")
    if not a.index.is_unique:
        raise ValueError("Duplicate census body")
    p = pop.join(a)
    eligible = p[
        (p.soma == "known")
        & ~p.index.isin(seed_ids)
        & p.V.between(*opt["vertices"])
        & p.nsk.between(*opt["nodes"])
        & p.union.le(opt["max_survey_candidates"])
    ]
    rng = np.random.default_rng(opt["seed"])
    pool = eligible.loc[rng.permutation(eligible.index)]
    if "quota" in opt:
        quota = opt["quota"]
        required = {"review"} if "scale_control" in opt else {"fit", "review"}
        if set(quota) != required or any(type(n) is not int or n <= 0 for n in quota.values()):
            raise ValueError("Expected positive quotas for all requested partitions")
        # Stratify by the frozen type partition before any cut or candidate is seen.
        # Visit a new type before revisiting an abundant type.
        priority = pool.groupby("group").cumcount()
        pool = pool.loc[priority.sort_values(kind="stable").index]
        selected = pd.concat([pool[pool.part == k].head(n) for k, n in quota.items()])
        if len(selected) != sum(quota.values()) or not set(selected.index).isdisjoint(seed_ids):
            raise ValueError("Insufficient novel competition bodies")
        return selected
    pool = pool.drop_duplicates("group")
    return pool.groupby("part").head(opt["per_part"])
