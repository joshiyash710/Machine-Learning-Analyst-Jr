"""
Week 4 runner: model evaluation & performance optimization.

Run from the repository root (after Week 3):
    python week4_model_evaluation/run_evaluation.py

Steps:
    1. Load the persisted best model + the held-out test split.
    2. Evaluate baseline metrics on the untouched test set.
    3. Run hyperparameter tuning (grid / randomized search).
    4. Re-evaluate the tuned model; compare against the pre-tuning result.
    5. Optimise the decision threshold for churn recall.
    6. Save confusion matrix, ROC/PR curves, and feature-importance plots.

Outputs:
    * outputs/metrics/week4_test_metrics.csv
    * outputs/models/tuned_model.joblib
    * outputs/figures/cm_*.png, roc_pr_*.png, importance_*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from src import config, evaluation, modeling


def _load_test_split():
    path = config.DATA_DIR / "processed" / "test_split.csv"
    if not path.exists():
        raise SystemExit("Run Week 3 first -- test_split.csv not found.")
    df = pd.read_csv(path)
    y = df[config.TARGET]
    X = df[config.ALL_FEATURES]
    return X, y


def _load_training_data():
    """Load the exact training split persisted by Week 3."""
    path = config.DATA_DIR / "processed" / "train_split.csv"
    if not path.exists():
        raise SystemExit("Run Week 3 first -- train_split.csv not found.")
    df = pd.read_csv(path)
    return df[config.ALL_FEATURES], df[config.TARGET]


def _evaluate(pipe, X_test, y_test, tag: str) -> dict:
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    metrics = evaluation.compute_metrics(y_test, y_pred, y_proba)
    print(f"\n[eval] {tag} metrics on hold-out test set:")
    for k, v in metrics.items():
        print(f"       {k:<10}: {v:.3f}")
    print(evaluation.text_report(y_test, y_pred))
    evaluation.plot_confusion(y_test, y_pred, tag)
    evaluation.plot_roc_pr(y_test, y_proba, tag)
    evaluation.plot_feature_importance(pipe, tag)
    metrics["model"] = tag
    return metrics


def main() -> None:
    print("=" * 70)
    print("WEEK 4  |  MODEL EVALUATION & OPTIMIZATION")
    print("=" * 70)

    X_test, y_test = _load_test_split()
    saved = joblib.load(config.MODELS_DIR / "best_model.joblib")
    best_name, base_pipe = saved["name"], saved["pipeline"]
    print(f"[load] Best model from Week 3: {best_name}")

    all_metrics = []

    # 1. Pre-tuning evaluation ------------------------------------------- #
    all_metrics.append(_evaluate(base_pipe, X_test, y_test,
                                 f"{best_name}_pretune"))

    # 2. Hyperparameter tuning ------------------------------------------- #
    X_train, y_train = _load_training_data()
    print(f"\n[tune] Tuning {best_name} on {len(X_train)} training rows...")
    if best_name == "random_forest":
        search = modeling.tune_random_forest(X_train, y_train)
    else:
        search = modeling.tune_logreg(X_train, y_train)
    print(f"[tune] Best CV ROC-AUC: {search.best_score_:.3f}")
    print(f"[tune] Best params: {search.best_params_}")

    tuned = search.best_estimator_
    joblib.dump({"name": f"{best_name}_tuned", "pipeline": tuned,
                 "params": search.best_params_},
                config.MODELS_DIR / "tuned_model.joblib")

    # 3. Post-tuning evaluation ------------------------------------------ #
    all_metrics.append(_evaluate(tuned, X_test, y_test, f"{best_name}_tuned"))

    # 4. Threshold optimisation for recall ------------------------------- #
    proba = tuned.predict_proba(X_test)[:, 1]
    thr = evaluation.find_best_threshold(y_test, proba, beta=2.0)
    print(f"\n[threshold] Recall-weighted (F2) optimum:")
    print(f"       threshold={thr['threshold']:.3f}  "
          f"precision={thr['precision']:.3f}  recall={thr['recall']:.3f}")
    print("       (Default 0.5 favours precision; lowering it catches more "
          "churners at the cost of more false alarms.)")

    # 5. Save metric comparison ------------------------------------------ #
    out = pd.DataFrame(all_metrics).set_index("model")
    metrics_path = config.METRICS_DIR / "week4_test_metrics.csv"
    out.to_csv(metrics_path)
    print(f"\n[eval] Saved test metrics comparison -> {metrics_path}")
    print("\nComparison (pre- vs post-tuning):")
    print(out.round(3).to_string())

    print("\nWeek 4 complete.\n")


if __name__ == "__main__":
    main()
