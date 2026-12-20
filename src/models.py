"""
Model definitions: three base learners (Logistic Regression, SVM, Random Forest),
a single Decision Tree reference, and two ensembles (soft voting, stacking).

Every preprocessing step lives *inside* an sklearn Pipeline so it is re-fit on
each training fold only. This matters a lot for the gene-expression data, where
picking genes on the full dataset before cross-validation leaks label
information (see experiment "leakage" in run_experiments.py).
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42


class TopVariance(BaseEstimator, TransformerMixin):
    """Unsupervised filter: keep the n most variable features (fit on train only)."""

    def __init__(self, n=5000):
        self.n = n

    def fit(self, X, y=None):
        X = np.asarray(X)
        n = min(self.n, X.shape[1])
        self.idx_ = np.sort(np.argsort(X.var(axis=0))[::-1][:n])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.idx_]


def _classifiers():
    return {
        "LogReg": LogisticRegression(max_iter=5000),
        "SVM": SVC(probability=True, random_state=SEED),
        # n_jobs=1 here: parallelism comes from GridSearchCV instead
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=1,
                                               random_state=SEED),
        "DecisionTree": DecisionTreeClassifier(random_state=SEED),
    }


def build_models(dataset):
    """Return {name: (pipeline, param_grid)} for 'gene' or 'symptom'."""
    clfs = _classifiers()
    models = {}
    for name, clf in clfs.items():
        if dataset == "gene":
            steps = [("var", TopVariance(5000)), ("scale", StandardScaler()),
                     ("select", SelectKBest(f_classif)), ("clf", clf)]
            grid = {"select__k": [50, 200, 1000]}
        else:
            steps = [("scale", StandardScaler()), ("clf", clf)]
            grid = {}
        if name == "LogReg":
            grid.update({"clf__C": [0.001, 0.01, 0.1, 1.0]})
        elif name == "SVM":
            grid = [dict(grid, clf__kernel=["linear"], clf__C=[0.001, 0.01, 0.1]),
                    dict(grid, clf__kernel=["rbf"], clf__C=[1, 10],
                         clf__gamma=["scale"])]
        elif name == "RandomForest":
            grid.update({"clf__max_features": ["sqrt", 0.2],
                         "clf__min_samples_leaf": [1, 5] if dataset == "gene" else [5, 20]})
        elif name == "DecisionTree":
            grid.update({"clf__max_depth": [2, 4, 8, None] if dataset == "gene"
                         else [3, 6, 10, None]})
        models[name] = (Pipeline(steps), grid)
    return models


BASE_FOR_ENSEMBLE = ["LogReg", "SVM", "RandomForest"]
