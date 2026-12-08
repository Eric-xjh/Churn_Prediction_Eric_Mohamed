"""Shared helpers for the archived experiments: same data and validation protocol as 3_Machine_Learning."""
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parent.parent
CLEAN, FEAT, RAW = ROOT / "Data" / "Cleaned_logs", ROOT / "Data" / "Features", ROOT / "Data" / "Raw"
CAT = ["level", "gender", "device", "browser"]
VAL_DATES = ["2018-10-31", "2018-11-05", "2018-11-10"]
CUTOFFS = [datetime(2018, 10, 8) + timedelta(days=k) for k in range(34)]
BASE = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=100, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=8, seed=0)
BASE_ROUNDS = 300


def assemble():
    """Train (with target) and test feature tables, as in step 3."""
    df = pd.read_parquet(FEAT / "features_train.parquet")
    df = df.merge(pd.read_parquet(CLEAN / "labels_train.parquet"), on=["userId", "cutoff"], how="left")
    te = pd.read_parquet(FEAT / "features_test.parquet")
    for c in CAT:
        df[c] = df[c].astype("category")
        te[c] = pd.Categorical(te[c], categories=df[c].cat.categories)
    F = [c for c in te.columns if c not in ("userId", "cutoff", "state")]
    return df, te, F


def user_folds(users, n=5, seed=0):
    u = np.array(sorted(pd.unique(users)))
    np.random.default_rng(seed).shuffle(u)
    g = {x: i % n for i, x in enumerate(u)}
    return pd.Series(users).map(g).values


def split(df, fold, v, k, gap=10, every_other=True):
    """Training rows: other user groups, dates <= v - gap. Validation rows: group k at date v."""
    tm = (datetime.strptime(v, "%Y-%m-%d") - timedelta(days=gap)).strftime("%Y-%m-%d")
    cut = df.cutoff.values
    keep = pd.to_datetime(df.cutoff).dt.day.values % 2 == 0 if every_other else np.ones(len(df), bool)
    tr = np.where((fold != k) & (cut <= tm) & keep)[0]
    va = np.where((fold == k) & (cut == v))[0]
    return tr, va


def metrics(y, p):
    auc = roc_auc_score(y, p)
    ba_best = max(balanced_accuracy_score(y, p > np.quantile(p, q)) for q in np.arange(0.5, 0.97, 0.005))
    return auc, ba_best, balanced_accuracy_score(y, p > p.mean())


def cv(df, fit_predict, dates=VAL_DATES, folds=range(5), gap=10):
    """fit_predict(train_idx, valid_idx) -> probabilities for valid_idx. Returns metrics per date and their mean."""
    fold = user_folds(df.userId.values)
    y = df.target.values
    rows = []
    for v in dates:
        idx, pred = [], []
        for k in folds:
            tr, va = split(df, fold, v, k, gap=gap)
            idx.append(va); pred.append(fit_predict(tr, va))
        idx, pred = np.concatenate(idx), np.concatenate(pred)
        rows.append(dict(date=v, **dict(zip(["AUC", "BA*", "BA"], metrics(y[idx], pred)))))
    res = pd.DataFrame(rows)
    return res, res[["AUC", "BA*", "BA"]].mean()


def lgb_fit_predict(df, cols, params=BASE, n_rounds=BASE_ROUNDS, target="target"):
    X, y = df[cols], df[target].values

    def fp(tr, va):
        m = lgb.train(params, lgb.Dataset(X.iloc[tr], y[tr]), n_rounds)
        return m.predict(X.iloc[va])
    return fp
