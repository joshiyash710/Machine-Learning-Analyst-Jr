"""
Model definitions and training (Week 3 implementation).

Provides:
  * a DummyClassifier baseline,
  * two competing models wrapped in full preprocess->model Pipelines
    (Logistic Regression and Random Forest),
  * stratified k-fold cross-validation scoring,
  * hyperparameter search (GridSearchCV / RandomizedSearchCV).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import loguniform, randint
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_validate)
from sklearn.pipeline import Pipeline

from . import config
from .preprocessing import build_preprocessor

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                           random_state=config.RANDOM_STATE)


# --------------------------------------------------------------------------- #
# Model zoo -- each returns a full Pipeline (preprocess + estimator)
# --------------------------------------------------------------------------- #
def make_baseline() -> Pipeline:
    """Majority-class baseline: the floor every real model must beat."""
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", DummyClassifier(strategy="most_frequent")),
    ])


def make_logreg() -> Pipeline:
    """Linear, interpretable baseline model. ``class_weight='balanced'``
    counteracts the ~27% churn class imbalance."""
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   random_state=config.RANDOM_STATE)),
    ])


def make_random_forest() -> Pipeline:
    """Non-linear ensemble capturing feature interactions."""
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                       n_jobs=-1,
                                       random_state=config.RANDOM_STATE)),
    ])


MODEL_FACTORY = {
    "baseline": make_baseline,
    "logistic_regression": make_logreg,
    "random_forest": make_random_forest,
}


# --------------------------------------------------------------------------- #
# Cross-validation scoring
# --------------------------------------------------------------------------- #
def cross_validate_model(pipe: Pipeline, X, y) -> dict:
    """Return mean +/- std of every metric across stratified k folds."""
    results = cross_validate(pipe, X, y, cv=cv_splitter(), scoring=SCORING,
                             n_jobs=-1, return_train_score=True)
    summary = {}
    for metric in SCORING:
        test = results[f"test_{metric}"]
        train = results[f"train_{metric}"]
        summary[metric] = {
            "test_mean": float(np.mean(test)),
            "test_std": float(np.std(test)),
            "train_mean": float(np.mean(train)),
            "gap": float(np.mean(train) - np.mean(test)),  # overfitting signal
        }
    return summary


# --------------------------------------------------------------------------- #
# Hyperparameter tuning
# --------------------------------------------------------------------------- #
def tune_logreg(X, y) -> GridSearchCV:
    """Exhaustive grid over the regularisation strength C."""
    grid = {"clf__C": [0.01, 0.1, 0.3, 1.0, 3.0, 10.0],
            "clf__penalty": ["l2"]}
    search = GridSearchCV(make_logreg(), grid, scoring="roc_auc",
                          cv=cv_splitter(), n_jobs=-1, refit=True)
    search.fit(X, y)
    return search


def tune_random_forest(X, y, n_iter: int = 25) -> RandomizedSearchCV:
    """Randomised search over the main tree/ensemble knobs."""
    dist = {
        "clf__n_estimators": randint(200, 600),
        "clf__max_depth": randint(4, 20),
        "clf__min_samples_leaf": randint(1, 20),
        "clf__max_features": ["sqrt", "log2", None],
    }
    search = RandomizedSearchCV(make_random_forest(), dist, n_iter=n_iter,
                                scoring="roc_auc", cv=cv_splitter(),
                                n_jobs=-1, random_state=config.RANDOM_STATE,
                                refit=True)
    search.fit(X, y)
    return search
