import numpy as np


def margins(score):
    """Rows hold the same query. Columns hold the same centered middle.

    [i,i] is a skip. [i,1-i] is a verified single cut plus the other middle.
    Averaging the row contrasts cancels every additive row or column effect.
    """
    if score.shape[1:] != (2, 2) or not np.isfinite(score).all():
        raise ValueError("Expected finite [block,query,middle] scores")
    skip = np.diagonal(score, axis1=1, axis2=2)
    direct = np.diagonal(score[:, :, ::-1], axis1=1, axis2=2)
    return direct, skip, (direct - skip).mean(1)


def contrasts(table, score, tol):
    direct, skip, difference = margins(score)
    margin = direct - skip
    frame = table.copy()
    for i, key in enumerate(("first", "second")):
        frame[key + "_direct"] = direct[:, i]
        frame[key + "_skip"] = skip[:, i]
    frame["margin"] = difference
    frame["correct"] = difference > tol
    frame["tie"] = abs(difference) <= tol
    frame["wrong"] = difference < -tol
    frame["ordered"] = (margin > tol).sum(1)
    frame["flat"] = (abs(margin) <= tol).sum(1)
    frame["reversed"] = (margin < -tol).sum(1)
    frame["both_orders"] = frame.ordered == 2
    frame["direct_positive"] = (direct > 0).sum(1)
    frame["skip_negative"] = (skip < 0).sum(1)
    frame["both_signs"] = ((direct > 0) & (skip < 0)).sum(1)
    frame["all_four"] = frame.both_signs == 2
    return frame
