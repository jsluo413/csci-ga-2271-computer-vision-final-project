import numpy as np
import pandas as pd
import json
from pathlib import Path
from numpy.linalg import norm


def match_radius(v, lab, pairs, anchors):
    """How close did the unrestricted visible search get to a fixed, unordered option?"""
    best = np.inf
    for a in (anchors, anchors[::-1]):
        p = pairs[(lab[pairs] == lab[a]).all(1)]
        if len(p):
            best = min(best, norm(v[p] - v[a], axis=-1).max(1).min())
    return best


def choose(sites, alternatives, arm):
    """Choose the nearest rival on a third piece if present, independently of model scores."""
    alts = alternatives[alternatives.key.isin(sites.key)]
    best = alts.sort_values(
        ["key", "third", "rival_gap", "rival"], ascending=[True, False, True, True]
    )
    best = best.drop_duplicates("key")
    r = sites[["key", "body", "case", "group"]].merge(
        best[["key", "rival", "third", "closer"]], on="key", validate="one_to_one"
    )
    r["arm"] = np.where(r.third, arm, "site")
    return r


def spread(positions, existing, spacing, limit):
    """Greedy spatial thinning of candidate pairs in priority order."""
    keep = []
    for i, pts in enumerate(positions):
        if any(
            np.linalg.norm(prev[:, None] - pts[None], axis=2).min() < spacing for prev in existing
        ):
            continue
        existing.append(pts)
        keep.append(i)
        if len(keep) == limit:
            break
    return keep


def parse_answers(path, mapping, version):
    doc = json.loads(Path(path).read_text())
    if doc.get("review") != version or not isinstance(doc.get("answers"), list):
        raise ValueError("Annotation file belongs to a different review")
    valid = {"X", "Y", "both", "neither", "uncertain", "required"}
    choices = {}
    for a in doc["answers"]:
        key, label = a["id"], a["choice"]
        if label not in valid or key not in mapping or key in choices:
            raise ValueError(f"Invalid or duplicate label: {key}")
        choices[key] = label
    return choices


def pick(margin, tol):
    return np.where(margin > tol, "X", np.where(margin < -tol, "Y", "tie"))


def paired(df, modes):
    rows = []
    for mode in modes:
        choice = df[mode]
        single = df.truth.isin(["X", "Y"])
        both = df.truth.eq("both")
        baseline = df.distance
        right, wrong = single & baseline.eq(df.truth), single & baseline.ne(df.truth) & baseline.ne(
            "tie"
        )
        hit = single & choice.eq(df.truth)
        miss = single & choice.ne(df.truth) & choice.ne("tie")
        rows.append(
            dict(
                method=mode,
                cases=len(df),
                bodies=df.body.nunique(),
                single=int(single.sum()),
                right=int(hit.sum()),
                wrong=int(miss.sum()),
                ties=int((single & choice.eq("tie")).sum()),
                both=int(both.sum()),
                acceptable=int(hit.sum() + both.sum()),
                decidable=int(single.sum() + both.sum()),
                distance_right=int(right.sum()),
                distance_wrong=int(wrong.sum()),
                retained=int((right & hit).sum()),
                broke=int((right & miss).sum()),
                rescued=int((wrong & hit).sum()),
                still_wrong=int((wrong & miss).sum()),
                pending=int(df.truth.eq("pending").sum()),
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = pd.read_csv("data/alternatives.csv")
    print(paired(data, ["distance", "local", "context"]).to_string(index=False))
