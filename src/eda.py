"""
Exploratory Data Analysis helpers (Week 2 implementation).

Every function saves a figure to ``outputs/figures/`` and returns its path, so
the Week 2 runner can produce a full visual EDA in one call.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend -> safe to run in any environment
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config

sns.set_theme(style="whitegrid", palette="colorblind")


def _save(fig, name: str) -> Path:
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_target_balance(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[config.TARGET].map({0: "Retained", 1: "Churned"}).value_counts()
    sns.barplot(x=counts.index, y=counts.values, ax=ax)
    ax.set_title("Target balance: churned vs retained")
    ax.set_ylabel("Customers")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v}\n({v/len(df):.1%})", ha="center", va="bottom")
    return _save(fig, "01_target_balance.png")


def plot_numeric_distributions(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, len(config.NUMERIC_FEATURES),
                             figsize=(5 * len(config.NUMERIC_FEATURES), 4))
    for ax, col in zip(axes, config.NUMERIC_FEATURES):
        sns.histplot(data=df, x=col, hue=df[config.TARGET].map({0: "Retained",
                     1: "Churned"}), kde=True, ax=ax, element="step")
        ax.set_title(f"{col} by churn")
    return _save(fig, "02_numeric_distributions.png")


def plot_boxplots(df: pd.DataFrame) -> Path:
    """Box plots reveal outliers and central tendency across the target."""
    fig, axes = plt.subplots(1, len(config.NUMERIC_FEATURES),
                             figsize=(5 * len(config.NUMERIC_FEATURES), 4))
    for ax, col in zip(axes, config.NUMERIC_FEATURES):
        sns.boxplot(data=df, x=df[config.TARGET].map({0: "Retained",
                    1: "Churned"}), y=col, ax=ax)
        ax.set_xlabel("")
        ax.set_title(f"{col} distribution & outliers")
    return _save(fig, "03_boxplots.png")


def plot_categorical_churn_rates(df: pd.DataFrame) -> Path:
    """Churn rate within each level of the highest-signal categoricals."""
    cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, col in zip(axes.ravel(), cols):
        rate = df.groupby(col)[config.TARGET].mean().sort_values()
        sns.barplot(x=rate.values, y=rate.index, ax=ax)
        ax.set_title(f"Churn rate by {col}")
        ax.set_xlabel("Churn rate")
        for i, v in enumerate(rate.values):
            ax.text(v, i, f" {v:.1%}", va="center")
    return _save(fig, "04_categorical_churn_rates.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> Path:
    """Correlation among numeric features + the (encoded) target."""
    fig, ax = plt.subplots(figsize=(6, 5))
    corr = df[config.NUMERIC_FEATURES + [config.TARGET]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("Numeric correlation matrix")
    return _save(fig, "05_correlation_heatmap.png")


def data_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column report: dtype, missing %, cardinality."""
    rows = []
    for col in df.columns:
        rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "missing_pct": round(df[col].isna().mean() * 100, 2),
            "n_unique": int(df[col].nunique()),
            "example": df[col].dropna().iloc[0] if df[col].notna().any() else None,
        })
    return pd.DataFrame(rows)


def run_full_eda(df: pd.DataFrame) -> list[Path]:
    """Generate every figure and return the list of saved paths."""
    return [
        plot_target_balance(df),
        plot_numeric_distributions(df),
        plot_boxplots(df),
        plot_categorical_churn_rates(df),
        plot_correlation_heatmap(df),
    ]
