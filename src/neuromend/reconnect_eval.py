import numpy as np
import pandas as pd


def table(path):
    return pd.read_csv(path, dtype={"body": str})


def classify(margin, tie):
    return "tie" if abs(margin) <= tie else ("right" if margin > 0 else "wrong")


def references(data, pred, tie):
    refs, events = [], []
    for info, den, rows, original, labels, gap, negative, start in data:
        p = pred[start : start + len(rows)] if pred is not None else None
        score = -gap if p is None else p[:, 0]
        top = "empty"
        if len(rows):
            best = np.flatnonzero(score.max() - score <= tie)
            top = rows[best[0]]["label"] if len(best) == 1 else "tie"
        events.append(dict(**info, **den, top=top))
        for t in range(den["refs"]):
            pos = [i for i, r in enumerate(rows) if r["y_edge"] == 1 and r["target"] == t]
            neg = sorted(negative[t])
            item = dict(
                **info,
                target=t,
                positive=len(pos),
                negative=len(neg),
                result="no_negative" if pos else "no_positive",
                top=top,
            )
            refs.append(item)
            if not pos:
                continue
            i = pos[int(score[pos].argmax())]
            expected = np.array(rows[i]["points_um"]) - rows[i]["centers"]
            shift = 0 if p is None else p[i, 1:].reshape(2, 3)
            err = np.linalg.norm(expected - shift, axis=1)
            item.update(
                pos=int(original[i]),
                positive_score=score[i],
                site_um=err.mean(),
                max_site_um=err.max(),
            )
            # Include unknown candidates on the same pair when auditing the winning site.
            # They cannot be counted as confirmed errors or used in the supervised loss.
            pair = frozenset(rows[i].get("pieces", ()))
            if pair:
                same = np.array([k for k, r in enumerate(rows) if frozenset(r["pieces"]) == pair])
                winners = same[score[same].max() - score[same] <= tie]
                item.update(
                    pair_top=rows[winners[0]]["label"] if len(winners) == 1 else "tie",
                    pair_size=len(same),
                    first_positive=1 + int((score[same] > score[i] + tie).sum()),
                )
            if not neg:
                continue
            j = neg[int(score[neg].argmax())]
            margin = score[i] - score[j]
            item.update(
                result=classify(margin, tie),
                margin=margin,
                neg=int(original[j]),
                negative_score=score[j],
                error_type=rows[j]["label"],
            )
            for kind in ("skip_middle", "wrong_site"):
                subset = [k for k in neg if rows[k]["label"] == kind]
                if subset:
                    diff = score[i] - score[subset].max()
                    item[kind] = classify(diff, tie)
                    if kind == "wrong_site":
                        item.update(
                            wrong_site_margin=diff,
                            delta_um=gap[subset].min() - gap[pos].min(),
                            verified_rank=1 + int((score[subset] > score[i] + tie).sum()),
                        )
    return pd.DataFrame(refs), pd.DataFrame(events)


def comparison(rows, base):
    """Pair changes within each distance stratum (ties excluded from changes)."""
    df = rows.merge(
        base[["key", "target", "result"]].rename(columns={"result": "distance"}),
        on=["key", "target"],
        validate="many_to_one",
    )
    local = df[df.method.eq("local")][["key", "target", "seed", "result"]].rename(
        columns={"result": "local"}
    )
    df = df.merge(local, how="left", on=["key", "target", "seed"], validate="many_to_one")
    df["right"] = df.result.eq("right")
    df["wrong"] = df.result.eq("wrong")
    df["tie"] = df.result.eq("tie")
    df["retained"] = df.distance.eq("right") & df.right
    df["broke"] = df.distance.eq("right") & df.wrong
    df["rescued"] = df.distance.eq("wrong") & df.right
    df["gained"] = df.distance.eq("wrong") & df.local.eq("wrong") & df.right
    df["lost"] = df.distance.eq("wrong") & df.local.eq("right") & df.wrong
    df["vs_local_gain"] = df.local.eq("wrong") & df.right
    df["vs_local_loss"] = df.local.eq("right") & df.wrong
    df["rankable"] = df.result.isin(["right", "wrong", "tie"])
    df["covered"] = df.positive.gt(0)
    df["cut"] = df.body + "_" + df.proposal.astype(str)
    df["distance_right"] = df.distance.eq("right")
    df["distance_wrong"] = df.distance.eq("wrong")
    df["negative_missing"] = df.result.eq("no_negative")
    return df


def summarize(df, keys):
    counts = [
        "covered",
        "negative_missing",
        "rankable",
        "right",
        "wrong",
        "tie",
        "distance_right",
        "distance_wrong",
        "retained",
        "broke",
        "rescued",
        "gained",
        "lost",
        "vs_local_gain",
        "vs_local_loss",
    ]
    g = df.groupby(keys)
    tab = (
        g[counts]
        .sum()
        .join(
            g.agg(
                refs=("key", "size"),
                cuts=("cut", "nunique"),
                site_mean_um=("site_um", "mean"),
                site_median_um=("site_um", "median"),
            )
        )
    )
    tab["accuracy"] = tab.right / tab.rankable.replace(0, np.nan)
    tab["correction"] = tab.rescued / tab.distance_wrong.replace(0, np.nan)
    tab["retention"] = tab.retained / tab.distance_right.replace(0, np.nan)
    tab["net_on_distance_errors"] = tab.gained - tab.lost
    for field in ("rankable", "distance_wrong"):
        tab[field + "_cuts"] = (
            df[df[field]].groupby(keys).cut.nunique().reindex(tab.index, fill_value=0)
        )
    return tab


def fixed_results(index, score, tol):
    q = index.start.to_numpy() + index["query"].to_numpy()
    pair = index.assign(score=score[q]).pivot(
        index=["body", "group", "proposal"], columns="arm", values="score"
    )
    pair["diff"] = pair.single - pair.double
    pair["right"] = pair["diff"] > tol
    pair["tie"] = pair["diff"].abs() <= tol
    pair["wrong"] = pair["diff"] < -tol
    pair["flipped"] = (pair.single > 0) & (pair.double < 0)
    assert (pair.right | pair.wrong | pair.tie).all()
    return pair.reset_index()
