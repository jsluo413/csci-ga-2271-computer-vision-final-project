import pandas as pd
from . import mix_recipe as mix


def budgets(local_shares, yields, cfg):
    rows = []
    for policy, frac in dict(local_shares, balanced=0.5).items():
        a, b = yields["local"], yields["slab"]
        for hard in cfg["hard_fractions"]:
            if not 0 <= hard < 1:
                raise ValueError("Invalid hard budget")
            n = cfg["usable_budget"]
            extra = round(n * hard)
            local = round((n - extra) * frac)
            slab = n - extra - local
            rows.append(
                dict(
                    policy=policy,
                    hard_fraction=hard,
                    regular_local_share=frac,
                    local_attempt_share=mix.quotas(frac, a, b),
                    local=local,
                    slab=slab,
                    hard=extra,
                    local_attempts=local / a,
                    slab_attempts=slab / b,
                )
            )
    return pd.DataFrame(rows)
