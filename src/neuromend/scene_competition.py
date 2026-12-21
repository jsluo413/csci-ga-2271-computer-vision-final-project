import numpy as np
from numpy.linalg import norm
from scipy.spatial import cKDTree


def coordinates(df, suffix):
    return df[[k + suffix for k in "xyz"]].to_numpy()


def alternatives(tab, queries, radius, separation, max_gap):
    """All anchored alternatives in a single body. No filtering on correctness or SWC."""
    keep = tab[tab.gap <= max_gap]
    anchors = np.vstack([coordinates(keep, s) for s in "ab"])
    owners = np.r_[keep.pa, keep.pb]
    ids = np.tile(keep.index.to_numpy(), 2)
    tree = cKDTree(anchors)
    for r in queries.itertuples():
        points = np.array([[r.xa, r.ya, r.za], [r.xb, r.yb, r.zb]])
        for j, (p, q) in enumerate(((r.pa, r.pb), (r.pb, r.pa))):
            for k in sorted(tree.query_ball_point(points[j], radius)):
                if owners[k] != p:
                    continue
                mate = (k + len(keep)) % len(anchors)
                other = owners[mate]
                if other == q and norm(anchors[mate] - points[1 - j]) <= separation:
                    continue
                alt = keep.loc[ids[k]]
                yield dict(
                    key=r.key,
                    body=str(r.body),
                    case=r.case,
                    side=j,
                    source=p,
                    original=q,
                    rival=int(ids[k]),
                    other=int(other),
                    va=int(alt.va),
                    vb=int(alt.vb),
                    anchor_um=norm(anchors[k] - points[j]),
                    gap=r.gap,
                    rival_gap=alt.gap,
                    third=other != q,
                    closer=alt.gap < r.gap,
                    aligned=bool(alt.aligned),
                    two_ends=bool(alt.both_end),
                    side_contact=bool(alt.side),
                )
