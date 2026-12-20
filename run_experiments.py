"""
Endometriosis ML final project - reproduces every table and figure.

Usage
-----
python run_experiments.py \
    --gene    data/GSE51981_series_matrix.txt.gz \
    --annot   data/GPL570.annot.gz \
    --symptom data/structured_endometriosis_data.csv

Add --quick for a fast smoke test (fewer CV repeats). Outputs go to results/
(CSV tables) and figures/ (PNG plots).
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, permutation_test_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data import SYMPTOM_FEATURES, load_gene_data, load_symptom_data
from src.evaluate import corrected_ttest, nested_cv, summarize
from src.models import SEED, TopVariance, build_models

COLORS = {"LogReg": "#2a6f97", "SVM": "#a44a3f", "RandomForest": "#3d8b5a",
          "DecisionTree": "#9a9a9a", "SoftVoting": "#c98a1b", "Stacking": "#6b4c9a"}
ORDER = ["LogReg", "SVM", "RandomForest", "DecisionTree", "SoftVoting", "Stacking"]
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})

RES, FIG = Path("results"), Path("figures")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"    figure -> figures/{name}.png")


# ==========================================================================
# Shared: main nested-CV comparison + its figures
# ==========================================================================
def main_comparison(tag, X, y, models, n_repeats, inner_splits=5):
    print(f"\n[{tag}] nested CV: 5-fold x {n_repeats} repeats, inner {inner_splits}-fold")
    folds, oof, params, selected = nested_cv(X, y, models, n_splits=5,
                                             n_repeats=n_repeats,
                                             inner_splits=inner_splits)
    folds.to_csv(RES / f"{tag}_folds.csv", index=False)
    params.to_csv(RES / f"{tag}_best_params.csv", index=False)
    summ = summarize(folds)
    summ.to_csv(RES / f"{tag}_summary.csv")
    print(summ[["AUC", "AUC_sd", "BalancedAcc", "Sensitivity", "Specificity"]].round(3))
    np.savez(RES / f"{tag}_oof.npz", **oof, y=np.asarray(y))

    # Statistical comparison against the best model
    best = summ.index[0]
    n = len(y)
    rows = []
    for m in summ.index[1:]:
        a = folds[folds.model == best].sort_values("fold").AUC.values
        b = folds[folds.model == m].sort_values("fold").AUC.values
        t, p = corrected_ttest(a, b, n_train=0.8 * n, n_test=0.2 * n)
        rows.append({"best": best, "vs": m, "mean_diff": (a - b).mean(), "t": t, "p": p})
    pd.DataFrame(rows).to_csv(RES / f"{tag}_ttests.csv", index=False)

    # ROC curves (mean over repeats)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    grid = np.linspace(0, 1, 201)
    for m in ORDER:
        if m not in oof:
            continue
        tprs = []
        for r in range(oof[m].shape[0]):
            fpr, tpr, _ = roc_curve(y, oof[m][r])
            tprs.append(np.interp(grid, fpr, tpr))
        ax.plot(grid, np.mean(tprs, 0), color=COLORS[m], lw=1.8,
                label=f"{m} (AUC {summ.loc[m, 'AUC']:.2f})")
    ax.plot([0, 1], [0, 1], ls="--", c="k", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"{tag}: out-of-fold ROC")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    save(fig, f"{tag}_roc")

    # Metric bars
    fig, ax = plt.subplots(figsize=(7, 3.4))
    mets = ["AUC", "BalancedAcc", "Sensitivity", "Specificity"]
    models_present = [m for m in ORDER if m in summ.index]
    w = 0.8 / len(models_present)
    for i, m in enumerate(models_present):
        ax.bar(np.arange(len(mets)) + i * w, summ.loc[m, mets], w,
               yerr=summ.loc[m, [x + "_sd" for x in mets]], color=COLORS[m],
               label=m, capsize=2, error_kw={"lw": 0.7})
    ax.set_xticks(np.arange(len(mets)) + 0.4 - w / 2, mets)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, c="k", lw=0.6, ls=":")
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.22))
    ax.set_ylabel("score (mean ± sd over outer folds)")
    save(fig, f"{tag}_metrics")

    # Ensemble diversity: correlation of base-model OOF probabilities
    base = ["LogReg", "SVM", "RandomForest", "DecisionTree"]
    P = pd.DataFrame({m: oof[m][0] for m in base})
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    sns.heatmap(P.corr(), annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax,
                cbar=False)
    ax.set_title(f"{tag}: correlation of model predictions")
    save(fig, f"{tag}_diversity")
    errs = pd.DataFrame({m: ((oof[m][0] >= 0.5).astype(int) != np.asarray(y))
                         for m in base})
    div = {"pred_corr": P.corr().round(3).to_dict(),
           "error_rate": errs.mean().round(3).to_dict(),
           "frac_samples_all3_wrong": float(errs[["LogReg", "SVM", "RandomForest"]]
                                            .all(axis=1).mean()),
           "frac_samples_any_wrong": float(errs[["LogReg", "SVM", "RandomForest"]]
                                           .any(axis=1).mean())}
    json.dump(div, open(RES / f"{tag}_diversity.json", "w"), indent=2)

    # Confusion matrices for best single model and both ensembles
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8))
    best_single = summ.drop(["SoftVoting", "Stacking"]).index[0]
    for ax, m in zip(axes, [best_single, "SoftVoting", "Stacking"]):
        cm = confusion_matrix(y, (oof[m][0] >= 0.5).astype(int))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", cbar=False, ax=ax,
                    xticklabels=["pred no-E", "pred E"], yticklabels=["no-E", "E"])
        ax.set_title(m, fontsize=9)
    save(fig, f"{tag}_confusion")
    return summ, folds, oof, params, selected


def learning_curve(tag, X, y, pipes, fractions, n_rep=10):
    """Test AUC vs. amount of training data (fixed, reasonable hyper-params)."""
    X, y = np.asarray(X, float), np.asarray(y)
    rows = []
    for r in range(n_rep):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y,
                                              random_state=SEED + r)
        for frac in fractions:
            if frac < 1:
                Xs, _, ys, _ = train_test_split(Xtr, ytr, train_size=frac, stratify=ytr,
                                                random_state=SEED + r)
            else:
                Xs, ys = Xtr, ytr
            for name, pipe in pipes.items():
                p = clone(pipe).fit(Xs, ys).predict_proba(Xte)[:, 1]
                rows.append({"rep": r, "frac": frac, "n_train": len(ys), "model": name,
                             "AUC": roc_auc_score(yte, p)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"{tag}_learning_curve.csv", index=False)
    return df


def plot_learning_curves(curves):
    fig, axes = plt.subplots(1, len(curves), figsize=(4.4 * len(curves), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (tag, df) in zip(axes, curves.items()):
        for m, g in df.groupby("model"):
            s = g.groupby("n_train").AUC.agg(["mean", "std"])
            ax.plot(s.index, s["mean"], "o-", color=COLORS[m], label=m, ms=3)
            ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"],
                            color=COLORS[m], alpha=0.15)
        ax.set(xlabel="training samples", title=tag, xscale="log")
        ax.axhline(0.5, c="k", lw=0.6, ls=":")
    axes[0].set_ylabel("held-out AUC")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "learning_curves")


def validation_curve_C(tag, X, y, base_steps, Cs):
    """Hyper-parameter sensitivity of LogReg's C (inverse regularisation)."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    rows = []
    for C in Cs:
        pipe = Pipeline(base_steps + [("clf", LogisticRegression(C=C, max_iter=5000))])
        s = cross_val_score(pipe, np.asarray(X, float), y, cv=cv, scoring="roc_auc",
                            n_jobs=-1)
        rows.append({"dataset": tag, "C": C, "AUC": s.mean(), "sd": s.std()})
    return pd.DataFrame(rows)


# ==========================================================================
# Gene-expression experiments
# ==========================================================================
def gene_experiments(args, n_repeats):
    print("\n========== GENE EXPRESSION (GSE51981) ==========")
    X, info, p2g, meta, label_col = load_gene_data(args.gene, args.annot)
    y = info["y"].values
    print(f"  samples={X.shape[0]}  probes={X.shape[1]}  label column='{label_col}'")
    print("  class counts:", info.y.value_counts().to_dict())
    print("  phase counts:", info.phase.value_counts().to_dict())
    print("  control types:", info.control_type.value_counts().to_dict())
    meta.to_csv(RES / "gene_metadata_raw.csv")
    info.to_csv(RES / "gene_labels.csv")
    pd.crosstab(info.control_type, info.phase).to_csv(RES / "gene_crosstab.csv")
    gene = lambda p: p2g.get(p, p)

    # ---- EDA: PCA coloured by disease and by cycle phase -------------------
    Xv = TopVariance(5000).fit_transform(X.values)
    Z = PCA(n_components=2, random_state=SEED).fit(StandardScaler().fit_transform(Xv))
    pcs = Z.transform(StandardScaler().fit_transform(Xv))
    ev = Z.explained_variance_ratio_
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, col, title in [(axes[0], "control_type", "coloured by diagnosis"),
                           (axes[1], "phase", "coloured by menstrual-cycle phase")]:
        for i, (lvl, idx) in enumerate(info.groupby(col).indices.items()):
            ax.scatter(pcs[idx, 0], pcs[idx, 1], s=14, alpha=0.8, label=lvl,
                       color=sns.color_palette("Set2")[i])
        ax.set(title=title, xlabel=f"PC1 ({ev[0]:.0%} var)")
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel(f"PC2 ({ev[1]:.0%} var)")
    save(fig, "gene_pca")
    # How much of PC1/PC2 is explained by phase vs disease (eta-squared)
    def eta2(v, g):
        grand = v.mean()
        ss_b = sum(len(v[g == k]) * (v[g == k].mean() - grand) ** 2 for k in np.unique(g))
        return ss_b / ((v - grand) ** 2).sum()
    pd.DataFrame({"PC": ["PC1", "PC2"],
                  "var_explained": ev,
                  "eta2_disease": [eta2(pcs[:, i], y) for i in range(2)],
                  "eta2_phase": [eta2(pcs[:, i], info.phase.values) for i in range(2)]}
                 ).to_csv(RES / "gene_pca_eta2.csv", index=False)

    # ---- Main comparison ---------------------------------------------------
    models = build_models("gene")
    summ, folds, oof, params, selected = main_comparison("gene", X.values, y, models,
                                                         n_repeats)

    # ---- Error analysis by phase and by control type -----------------------
    rows = []
    for m in ["LogReg", "SVM", "RandomForest", "SoftVoting", "Stacking"]:
        p = oof[m].mean(0)
        for ph in sorted(info.phase.unique()):
            mask = (info.phase == ph).values
            if len(np.unique(y[mask])) == 2:
                rows.append({"model": m, "group": f"phase={ph}", "n": mask.sum(),
                             "AUC": roc_auc_score(y[mask], p[mask])})
        for ct in ["normal control", "other pathology"]:
            mask = (info.control_type.isin([ct, "endometriosis"])).values
            if (info.control_type == ct).sum() > 0:
                rows.append({"model": m, "group": f"E vs {ct}", "n": mask.sum(),
                             "AUC": roc_auc_score(y[mask], p[mask])})
    pd.DataFrame(rows).to_csv(RES / "gene_subgroup_auc.csv", index=False)
    best = summ.index[0]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    sns.stripplot(x=info.control_type.values, y=oof[best].mean(0), hue=info.phase.values,
                  dodge=True, size=3.5, ax=ax, palette="Set2")
    ax.axhline(0.5, c="k", lw=0.6, ls=":")
    ax.set(ylabel=f"{best}: P(endometriosis)", title="Out-of-fold scores by group")
    ax.legend(title="phase", fontsize=7, frameon=False)
    save(fig, "gene_scores_by_group")

    # ---- Number-of-genes sweep ---------------------------------------------
    print("\n[gene] sweep over number of selected genes k")
    ks = [5, 10, 25, 50, 100, 200, 500, 1000, 2000, 5000]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    sweep_models = {
        "LogReg": LogisticRegression(C=0.01, max_iter=5000),
        "SVM": clone(models["SVM"][0].named_steps["clf"]).set_params(kernel="linear", C=0.01),
        "RandomForest": clone(models["RandomForest"][0].named_steps["clf"]),
    }
    rows = []
    for k in ks:
        for m, clf in sweep_models.items():
            pipe = Pipeline([("var", TopVariance(5000)), ("scale", StandardScaler()),
                             ("select", SelectKBest(f_classif, k=k)), ("clf", clf)])
            s = cross_val_score(pipe, X.values, y, cv=cv, scoring="roc_auc", n_jobs=-1)
            rows.append({"k": k, "model": m, "AUC": s.mean(), "sd": s.std()})
    ksw = pd.DataFrame(rows)
    ksw.to_csv(RES / "gene_k_sweep.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for m, g in ksw.groupby("model"):
        ax.errorbar(g.k, g.AUC, yerr=g.sd, fmt="o-", ms=3, capsize=2, color=COLORS[m],
                    label=m)
    ax.set(xscale="log", xlabel="genes selected (k, ANOVA F)", ylabel="CV AUC",
           title="How many genes are needed?")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "gene_k_sweep")

    # ---- Leakage demonstration ---------------------------------------------
    print("\n[gene] leakage demo: feature selection outside vs inside CV")
    rng = np.random.default_rng(SEED)
    k = 50
    lr = LogisticRegression(C=0.01, max_iter=5000)
    right = Pipeline([("var", TopVariance(5000)), ("scale", StandardScaler()),
                      ("select", SelectKBest(f_classif, k=k)), ("clf", lr)])
    rows = []
    for trial in range(5):
        for lbl_name, yy in [("true labels", y), ("shuffled labels", rng.permutation(y))]:
            cvt = StratifiedKFold(5, shuffle=True, random_state=SEED + trial)
            s_right = cross_val_score(right, X.values, yy, cv=cvt, scoring="roc_auc")
            # WRONG: choose the k genes using ALL samples, then cross-validate
            Xs = SelectKBest(f_classif, k=k).fit_transform(
                StandardScaler().fit_transform(TopVariance(5000).fit_transform(X.values)), yy)
            s_wrong = cross_val_score(Pipeline([("scale", StandardScaler()), ("clf", lr)]),
                                      Xs, yy, cv=cvt, scoring="roc_auc")
            rows += [{"trial": trial, "labels": lbl_name, "protocol": "selection inside CV",
                      "AUC": s_right.mean()},
                     {"trial": trial, "labels": lbl_name, "protocol": "selection before CV (leaky)",
                      "AUC": s_wrong.mean()}]
    leak = pd.DataFrame(rows)
    leak.to_csv(RES / "gene_leakage.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    sns.barplot(leak, x="labels", y="AUC", hue="protocol", ax=ax, errorbar="sd",
                palette=["#2a6f97", "#c0504d"])
    ax.axhline(0.5, c="k", lw=0.6, ls=":")
    ax.set(ylim=(0, 1.05), xlabel="", title="Data leakage inflates AUC")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=2)
    save(fig, "gene_leakage")

    # ---- Permutation test of the correct pipeline -------------------------
    print("\n[gene] permutation test (100 label shuffles)")
    score, perm, pval = permutation_test_score(
        right, X.values, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="roc_auc", n_permutations=100, n_jobs=-1, random_state=SEED)
    json.dump({"AUC": score, "perm_mean": perm.mean(), "perm_sd": perm.std(),
               "p_value": pval}, open(RES / "gene_permutation.json", "w"), indent=2)
    fig, ax = plt.subplots(figsize=(4.6, 3))
    ax.hist(perm, bins=20, color="#bbbbbb", label="shuffled labels")
    ax.axvline(score, color="#2a6f97", lw=2, label=f"true labels (AUC {score:.2f})")
    ax.set(xlabel="CV AUC", ylabel="count", title=f"Permutation test, p = {pval:.3f}")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "gene_permutation")

    # ---- Biomarker genes: how often is each probe selected across folds ----
    sel = selected["LogReg"]
    cnt = pd.Series(np.concatenate(sel)).value_counts() / len(sel)
    probes = X.columns.values
    # fit once on all data for effect sizes / RF importance (interpretation only)
    pipe = Pipeline([("var", TopVariance(5000)), ("scale", StandardScaler()),
                     ("select", SelectKBest(f_classif, k=200)),
                     ("clf", clone(models["RandomForest"][0].named_steps["clf"]))]).fit(X.values, y)
    cols = np.arange(X.shape[1])[pipe.named_steps["var"].idx_][pipe.named_steps["select"].get_support()]
    imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=cols)
    top = pd.DataFrame({"probe": probes[cnt.index], "gene": [gene(p) for p in probes[cnt.index]],
                        "selection_freq": cnt.values})
    top["mean_E"] = [X.iloc[y == 1, i].mean() for i in cnt.index]
    top["mean_noE"] = [X.iloc[y == 0, i].mean() for i in cnt.index]
    top["log2FC"] = top.mean_E - top.mean_noE
    top["rf_importance"] = [imp.get(i, 0.0) for i in cnt.index]
    top = top.sort_values(["selection_freq", "rf_importance"], ascending=False)
    top.head(50).to_csv(RES / "gene_top_genes.csv", index=False)
    show = top.head(8)
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.2))
    for ax, (_, r) in zip(axes.ravel(), show.iterrows()):
        v = X[r.probe]
        sns.boxplot(x=info.control_type.values, y=v.values, ax=ax, hue=info.control_type.values,
                    palette="Set2", fliersize=1.5, legend=False,
                    order=["endometriosis", "normal control", "other pathology"])
        ax.set_title(f"{r.gene}", fontsize=9)
        ax.set_xticks([0, 1, 2], ["E", "normal", "other"], fontsize=7)
        ax.set_ylabel("")
    axes[0, 0].set_ylabel("log2 expression")
    fig.suptitle("Most consistently selected genes (across outer folds)", fontsize=10)
    fig.tight_layout()
    save(fig, "gene_top_genes")

    # ---- Learning curve ------------------------------------------------------
    print("\n[gene] learning curve")
    def gpipe(clf, kk=200):
        return Pipeline([("var", TopVariance(5000)), ("scale", StandardScaler()),
                         ("select", SelectKBest(f_classif, k=kk)), ("clf", clf)])
    lc = learning_curve("gene", X.values, y,
                        {"LogReg": gpipe(LogisticRegression(C=0.01, max_iter=5000)),
                         "RandomForest": gpipe(clone(sweep_models["RandomForest"]))},
                        fractions=[0.2, 0.35, 0.5, 0.7, 1.0], n_rep=8)

    vc = validation_curve_C("gene", X.values, y,
                            [("var", TopVariance(5000)), ("scale", StandardScaler()),
                             ("select", SelectKBest(f_classif, k=200))],
                            [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100])
    return summ, lc, vc


# ==========================================================================
# Symptom-table experiments
# ==========================================================================
def symptom_experiments(args, n_repeats):
    print("\n========== SYMPTOM TABLE (Kaggle) ==========")
    X, y = load_symptom_data(args.symptom)
    print(f"  rows={len(y)}  positives={y.mean():.1%}")
    X.describe().T.to_csv(RES / "symptom_describe.csv")

    # ---- EDA -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(9, 5))
    for ax, f in zip(axes.ravel(), SYMPTOM_FEATURES):
        if X[f].nunique() <= 2:
            pd.crosstab(X[f], y, normalize="index")[1].plot.bar(ax=ax, color="#a44a3f")
            ax.set(ylabel="P(diagnosis=1)", ylim=(0, 1), title=f)
            ax.tick_params(axis="x", rotation=0)
        else:
            for lbl, c in [(0, "#2a6f97"), (1, "#a44a3f")]:
                ax.hist(X.loc[y == lbl, f], bins=30, alpha=0.55, density=True, color=c,
                        label=f"Diagnosis={lbl}")
            ax.set_title(f)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "symptom_eda")
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    sns.heatmap(pd.concat([X, y], axis=1).corr(), annot=True, fmt=".2f", cmap="RdBu_r",
                vmin=-1, vmax=1, ax=ax, cbar=False, annot_kws={"size": 7})
    ax.set_title("Feature correlations")
    save(fig, "symptom_corr")
    uni = pd.DataFrame({"feature": SYMPTOM_FEATURES,
                        "univariate_AUC": [max(roc_auc_score(y, X[f]), 1 - roc_auc_score(y, X[f]))
                                           for f in SYMPTOM_FEATURES]})
    uni.to_csv(RES / "symptom_univariate_auc.csv", index=False)

    # ---- Main comparison -----------------------------------------------------
    models = build_models("symptom")
    summ, folds, oof, params, _ = main_comparison("symptom", X.values, y.values, models,
                                                  n_repeats, inner_splits=3)

    # ---- Feature engineering: does a richer model space help? --------------
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    rows = []
    for name, pipe in {
        "LogReg (6 raw features)": Pipeline([("s", StandardScaler()),
                                             ("c", LogisticRegression(max_iter=2000))]),
        "LogReg + all pairwise interactions & squares (27 features)": Pipeline(
            [("p", PolynomialFeatures(2, include_bias=False)), ("s", StandardScaler()),
             ("c", LogisticRegression(max_iter=5000))]),
        "LogReg + cubic terms (83 features)": Pipeline(
            [("p", PolynomialFeatures(3, include_bias=False)), ("s", StandardScaler()),
             ("c", LogisticRegression(C=0.1, max_iter=5000))]),
    }.items():
        s = cross_val_score(pipe, X.values, y.values, cv=cv, scoring="roc_auc", n_jobs=-1)
        rows.append({"model": name, "AUC": s.mean(), "sd": s.std()})
    pd.DataFrame(rows).to_csv(RES / "symptom_feature_engineering.csv", index=False)

    # ---- Permutation importance (held-out split) ---------------------------
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y,
                                          random_state=SEED)
    rows = []
    for m in ["LogReg", "RandomForest"]:
        pipe, grid = models[m]
        best_params = (params[params.model == m].drop(columns=["fold", "model", "inner_AUC"])
                       .dropna(axis=1).mode().iloc[0].to_dict())
        # pandas stores ints as floats in a mixed table; restore them
        best_params = {k: int(v) if isinstance(v, float) and v.is_integer() and "C" not in k
                       else v for k, v in best_params.items()}
        est = clone(pipe).set_params(**best_params).fit(Xtr, ytr)
        pi = permutation_importance(est, Xte, yte, scoring="roc_auc", n_repeats=20,
                                    random_state=SEED, n_jobs=-1)
        for f, mu, sd in zip(SYMPTOM_FEATURES, pi.importances_mean, pi.importances_std):
            rows.append({"model": m, "feature": f, "drop_in_AUC": mu, "sd": sd})
    pim = pd.DataFrame(rows)
    pim.to_csv(RES / "symptom_permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.barplot(pim, y="feature", x="drop_in_AUC", hue="model", ax=ax,
                palette=[COLORS["LogReg"], COLORS["RandomForest"]])
    ax.set(xlabel="drop in held-out AUC when feature is shuffled", ylabel="",
           title="Permutation importance")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "symptom_importance")

    print("\n[symptom] learning curve")
    lc = learning_curve("symptom", X.values, y.values,
                        {"LogReg": Pipeline([("s", StandardScaler()),
                                             ("c", LogisticRegression(max_iter=2000))]),
                         "RandomForest": Pipeline([("s", StandardScaler()),
                                                   ("c", clone(models["RandomForest"][0]
                                                               .named_steps["clf"])
                                                    .set_params(min_samples_leaf=20))])},
                        fractions=[0.01, 0.03, 0.1, 0.3, 1.0], n_rep=5)
    vc = validation_curve_C("symptom", X.values, y.values, [("scale", StandardScaler())],
                            [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100])
    return summ, lc, vc


# ==========================================================================
def comparison_figures(summaries, curves, vcs):
    print("\n========== CROSS-DATASET COMPARISON ==========")
    comb = pd.concat({k: v["AUC"] for k, v in summaries.items()}, axis=1)
    comb_sd = pd.concat({k: v["AUC_sd"] for k, v in summaries.items()}, axis=1)
    comb = comb.reindex([m for m in ORDER if m in comb.index])
    comb.to_csv(RES / "comparison_auc.csv")
    print(comb.round(3))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = np.arange(len(comb))
    for i, (ds, c) in enumerate(zip(comb.columns, ["#3d8b5a", "#a44a3f"])):
        ax.bar(x + i * 0.38, comb[ds], 0.38, yerr=comb_sd.loc[comb.index, ds], color=c,
               label=ds, capsize=2)
    ax.set_xticks(x + 0.19, comb.index, fontsize=8)
    ax.axhline(0.5, c="k", lw=0.6, ls=":")
    ax.set(ylim=(0, 1.05), ylabel="nested-CV AUC", title="Same algorithms, different data")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, "comparison_auc")
    if curves:
        plot_learning_curves(curves)
    if vcs:
        vc = pd.concat(vcs)
        vc.to_csv(RES / "validation_curve_C.csv", index=False)
        fig, ax = plt.subplots(figsize=(4.6, 3))
        for (ds, g), c in zip(vc.groupby("dataset"), ["#3d8b5a", "#a44a3f"]):
            ax.errorbar(g.C, g.AUC, yerr=g.sd, fmt="o-", ms=3, capsize=2, color=c, label=ds)
        ax.set(xscale="log", xlabel="C (inverse L2 strength)", ylabel="CV AUC",
               title="LogReg regularisation sensitivity")
        ax.axhline(0.5, c="k", lw=0.6, ls=":")
        ax.legend(frameon=False)
        save(fig, "validation_curve_C")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gene", help="GSE51981_series_matrix.txt(.gz)")
    ap.add_argument("--annot", help="GPL570.annot(.gz) for gene symbols (optional)")
    ap.add_argument("--symptom", help="structured_endometriosis_data.csv")
    ap.add_argument("--quick", action="store_true", help="1 CV repeat (smoke test)")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    t0 = time.time()
    summaries, curves, vcs = {}, {}, []
    if args.gene:
        s, lc, vc = gene_experiments(args, n_repeats=1 if args.quick else 3)
        summaries["gene expression (GSE51981)"], curves["gene expression"] = s, lc
        vcs.append(vc)
    if args.symptom:
        s, lc, vc = symptom_experiments(args, n_repeats=1 if args.quick else 2)
        summaries["symptoms (Kaggle)"], curves["symptoms"] = s, lc
        vcs.append(vc)
    if summaries:
        comparison_figures(summaries, curves, vcs)
    print(f"\nDone in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
