"""
Evaluation and diagnostics (Week 4 implementation).

Computes the full metric suite on a hold-out set and saves diagnostic plots:
confusion matrix, ROC curve, precision-recall curve, and (when available)
model feature importances / coefficients.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, classification_report,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from . import config


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Return the headline classification metrics as a flat dict."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def text_report(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred,
                                 target_names=["Retained", "Churned"])


def plot_confusion(y_true, y_pred, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["Retained", "Churned"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix - {name}")
    path = config.FIGURES_DIR / f"cm_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_roc_pr(y_true, y_proba, name: str) -> Path:
    """ROC and precision-recall curves side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    ax1.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_proba):.3f}")
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax1.set(xlabel="False positive rate", ylabel="True positive rate",
            title=f"ROC curve - {name}")
    ax1.legend(loc="lower right")

    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    ax2.plot(rec, prec,
             label=f"AP = {average_precision_score(y_true, y_proba):.3f}")
    ax2.axhline(np.mean(y_true), ls="--", color="k", alpha=0.5,
                label="No-skill")
    ax2.set(xlabel="Recall", ylabel="Precision",
            title=f"Precision-Recall - {name}")
    ax2.legend(loc="upper right")

    path = config.FIGURES_DIR / f"roc_pr_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_feature_importance(fitted_pipe, name: str, top_n: int = 15) -> Path | None:
    """Extract importances (trees) or |coefficients| (linear) and plot top-N."""
    prep = fitted_pipe.named_steps["prep"]
    clf = fitted_pipe.named_steps["clf"]
    try:
        feat_names = prep.get_feature_names_out()
    except Exception:
        return None

    if hasattr(clf, "feature_importances_"):
        vals = clf.feature_importances_
        xlabel = "Importance"
    elif hasattr(clf, "coef_"):
        vals = np.abs(clf.coef_).ravel()
        xlabel = "|Coefficient|"
    else:
        return None

    order = np.argsort(vals)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(range(len(order)), vals[order][::-1])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([feat_names[i] for i in order][::-1], fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(f"Top {top_n} features - {name}")
    path = config.FIGURES_DIR / f"importance_{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def find_best_threshold(y_true, y_proba, beta: float = 1.0) -> dict:
    """Scan thresholds and pick the one maximising F-beta.

    For churn, recall matters (missing a churner is costly), so beta > 1
    can be used to weight recall more heavily than precision.
    """
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    prec, rec = prec[:-1], rec[:-1]  # align with thresholds
    denom = (beta ** 2 * prec) + rec
    fbeta = np.where(denom > 0, (1 + beta ** 2) * prec * rec / denom, 0)
    best = int(np.argmax(fbeta))
    return {
        "threshold": float(thr[best]),
        "precision": float(prec[best]),
        "recall": float(rec[best]),
        "fbeta": float(fbeta[best]),
        "beta": beta,
    }
