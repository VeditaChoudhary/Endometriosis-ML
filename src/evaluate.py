"""
Nested cross-validation with out-of-fold predictions, the two ensembles,
metrics, and the corrected resampled t-test for comparing models.

Outer loop  : RepeatedStratifiedKFold -> unbiased performance estimate
Inner loop  : GridSearchCV (StratifiedKFold) -> hyper-parameter choice
Ensembles   : built from the *tuned* base models inside every outer fold
"""
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict)

from .models import BASE_FOR_ENSEMBLE, SEED


def metrics(y_true, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {
        "AUC": roc_auc_score(y_true, prob),
        "Accuracy": accuracy_score(y_true, pred),
        "BalancedAcc": balanced_accuracy_score(y_true, pred),
        "Sensitivity": recall_score(y_true, pred, pos_label=1),
        "Specificity": recall_score(y_true, pred, pos_label=0),
        "F1": f1_score(y_true, pred),
    }


def nested_cv(X, y, models, n_splits=5, n_repeats=3, inner_splits=5,
              n_jobs=-1, verbose=True):
    """Run nested CV for every base model plus SoftVoting and Stacking.

    Returns
    -------
    fold_df  : per-outer-fold metrics for every model
    oof      : {model: array (n_repeats, n_samples)} out-of-fold probabilities
    params   : list of dicts with the best inner-CV params per fold
    selected : {model: list of arrays of selected column indices per fold}
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                    random_state=SEED)
    names = list(models) + ["SoftVoting", "Stacking"]
    oof = {m: np.full((n_repeats, len(y)), np.nan) for m in names}
    rows, params, selected = [], [], {m: [] for m in models}

    for f, (tr, te) in enumerate(outer.split(X, y)):
        rep = f // n_splits
        t0 = time.time()
        inner = StratifiedKFold(inner_splits, shuffle=True, random_state=SEED + f)
        probs_te, fitted = {}, {}
        for name, (pipe, grid) in models.items():
            gs = GridSearchCV(clone(pipe), grid, cv=inner, scoring="roc_auc",
                              n_jobs=n_jobs, refit=True)
            gs.fit(X[tr], y[tr])
            fitted[name] = gs.best_estimator_
            probs_te[name] = gs.predict_proba(X[te])[:, 1]
            params.append({"fold": f, "model": name, **gs.best_params_,
                           "inner_AUC": gs.best_score_})
            selected[name].append(_selected_columns(gs.best_estimator_, X.shape[1]))

        # --- Ensemble 1: soft voting = mean of tuned base-model probabilities
        probs_te["SoftVoting"] = np.mean([probs_te[m] for m in BASE_FOR_ENSEMBLE], axis=0)

        # --- Ensemble 2: stacking. Meta-features on the outer-train set are
        # out-of-fold predictions of each tuned base model (inner CV), so the
        # meta-learner never sees predictions made on a model's own training data.
        Z_tr = np.column_stack([
            cross_val_predict(clone(fitted[m]), X[tr], y[tr], cv=inner,
                              method="predict_proba", n_jobs=n_jobs)[:, 1]
            for m in BASE_FOR_ENSEMBLE])
        Z_te = np.column_stack([probs_te[m] for m in BASE_FOR_ENSEMBLE])
        meta = LogisticRegression(C=1.0).fit(Z_tr, y[tr])
        probs_te["Stacking"] = meta.predict_proba(Z_te)[:, 1]
        params.append({"fold": f, "model": "Stacking",
                       **{f"w_{m}": w for m, w in zip(BASE_FOR_ENSEMBLE, meta.coef_[0])}})

        for name in names:
            oof[name][rep, te] = probs_te[name]
            rows.append({"fold": f, "repeat": rep, "model": name,
                         **metrics(y[te], probs_te[name])})
        if verbose:
            aucs = " ".join(f"{n}={rows[-len(names)+i]['AUC']:.3f}"
                            for i, n in enumerate(names))
            print(f"  outer fold {f+1}/{n_splits*n_repeats} ({time.time()-t0:.0f}s): {aucs}",
                  flush=True)
    return pd.DataFrame(rows), oof, pd.DataFrame(params), selected


def _selected_columns(pipe, n_features):
    """Recover which original columns survived TopVariance + SelectKBest."""
    idx = np.arange(n_features)
    if "var" in pipe.named_steps:
        idx = idx[pipe.named_steps["var"].idx_]
    if "select" in pipe.named_steps:
        idx = idx[pipe.named_steps["select"].get_support()]
    return idx


def summarize(fold_df):
    g = fold_df.groupby("model")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True)
    out = pd.DataFrame(index=mean.index)
    for c in ["AUC", "Accuracy", "BalancedAcc", "Sensitivity", "Specificity", "F1"]:
        out[c] = mean[c]
        out[c + "_sd"] = std[c]
    return out.sort_values("AUC", ascending=False)


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold CV.

    The ordinary paired t-test is over-confident because CV training sets
    overlap; the correction inflates the variance by (1/J + n_test/n_train).
    """
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return t, p
