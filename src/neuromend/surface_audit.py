"""Per-body source diagnostics. Fit the classifier on separate cell types."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def weights(df):
    # Each body, then each distinct physical site within that body, has equal mass per class.
    role = df.scheme.eq("real").astype(int)
    key = pd.Series(np.where(role == 1, df.slot, df.proposal), index=df.index)
    rep = key.groupby([role, df.body, key]).transform("size")
    sites = key.groupby([role, df.body]).transform("nunique")
    bodies = df.body.groupby(role).transform("nunique")
    return len(df) / (2 * (bodies * sites * rep).to_numpy(float))


def common(a, schemes):
    groups = a.groupby("body").scheme.agg(set)
    valid = groups.index[groups.apply(lambda s: set(schemes + ["real"]) <= s)]
    return a[a.body.isin(valid)].copy()


def scores(train, test, cols, method, seed, flip=None):
    """No metadata or precomputed geometric variables in the input matrix."""
    if not all(k.startswith("pc_") for k in cols):
        raise ValueError("Feature leakage")
    if set(train.group).intersection(test.group):
        raise ValueError("shared cell type")
    xt, xv = train[cols].to_numpy(), test[cols].to_numpy()
    y = train.scheme.ne("real").astype(int).to_numpy()
    w = weights(train)
    if flip is not None:
        y = y ^ train.body.map(flip).to_numpy(int)
    if method == "linear":
        scaler = StandardScaler().fit(xt, sample_weight=w)
        xt, xv = scaler.transform(xt), scaler.transform(xv)
        model = LogisticRegression(C=0.04, max_iter=1000)
    elif method == "trees":
        model = ExtraTreesClassifier(
            n_estimators=220, min_samples_leaf=2, n_jobs=1, random_state=seed
        )
    elif method == "forest":
        model = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=1, random_state=seed + 1
        )
    else:
        raise ValueError(method)
    model.fit(xt, y, sample_weight=w)
    return model.predict_proba(xv)[:, 1]


def auc(y, p, w):
    return roc_auc_score(y, p, sample_weight=w)


def bootstrap(y, p, w, group, seed, reps):
    """AUC using tie-aware pairwise comparisons and joint type-level weights."""
    inv, names = pd.factorize(np.asarray(group))
    k = len(names)
    a, b = np.flatnonzero(y), np.flatnonzero(1 - y)
    comp = (p[a, None] > p[b]) + 0.5 * (p[a, None] == p[b])
    mass = w[a, None] * w[b]
    key = inv[a, None] * k + inv[b]
    count = np.bincount(key.ravel(), weights=mass.ravel(), minlength=k * k).reshape(k, k)
    wins = np.bincount(key.ravel(), weights=(mass * comp).ravel(), minlength=k * k).reshape(k, k)
    draws = np.random.default_rng(seed).multinomial(k, np.ones(k) / k, reps)
    denom = ((draws @ count) * draws).sum(1)
    num = ((draws @ wins) * draws).sum(1)
    return num[denom > 0] / denom[denom > 0]
