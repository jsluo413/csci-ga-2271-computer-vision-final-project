import numpy as np
import pandas as pd
from .whole_inputs import skeleton_distances_within


def coverage(forest, fragments, nodes, refs, tol):
    """Union over the human-accepted references, allowing exchange of endpoints."""
    pair = np.zeros(len(nodes), bool)
    site = np.zeros(len(nodes), bool)
    for fa, fb, na, nb in refs:
        targets = []
        for sample in (na, nb):
            index = forest.id_to_index[sample]
            rows = skeleton_distances_within(*forest.neighbors(), forest.xyz, index, tol)
            targets.append(forest.ids[list(rows)])
        for left, right in ((0, 1), (1, 0)):
            hit = (fragments[:, left] == fa) & (fragments[:, right] == fb)
            pair |= hit
            site |= hit & np.isin(nodes[:, left], targets[0]) & np.isin(nodes[:, right], targets[1])
    return pair, site


def compare_hits(rows, baseline, modes):
    """Count paired gains and losses. Reject missing or non-binary decisions."""
    if not len(rows) or not rows[[baseline, *modes]].isin([0, 1]).all().all():
        raise ValueError("Expected paired binary outcomes")
    ref = rows[baseline].astype(bool)
    records = []
    for mode in modes:
        hit = rows[mode].astype(bool)
        change = hit.astype(int) - ref.astype(int)
        by_body = change.groupby(rows.body).sum()
        records.append(
            dict(
                method=mode,
                sites=len(rows),
                hits=int(hit.sum()),
                fixed=int((hit & ~ref).sum()),
                broke=int((ref & ~hit).sum()),
                improved=int((by_body > 0).sum()),
                declined=int((by_body < 0).sum()),
            )
        )
    return pd.DataFrame(records).set_index("method")


if __name__ == "__main__":
    rows = pd.read_csv("data/historical.csv")
    print(
        compare_hits(
            rows, "nsk_distance", ["nsk_distance", "distance", "local", "geometry", "context"]
        )
    )
    print("Context partner hits", rows.context_partner.sum())
