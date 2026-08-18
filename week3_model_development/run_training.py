"""
Week 3 runner: model development & training.

Run from the repository root:
    python week3_model_development/run_training.py

Steps:
    1. Load cleaned data (falls back to cleaning raw if needed).
    2. Stratified train/test split.
    3. Establish a majority-class baseline.
    4. Cross-validate Logistic Regression and Random Forest.
    5. Fit the best CV model on the full training set and persist it.

Outputs:
    * outputs/metrics/week3_cv_results.csv
    * outputs/models/best_model.joblib
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config, modeling
from src.data import load_data
from src.preprocessing import clean_raw, split_X_y


def _load_clean() -> pd.DataFrame:
    clean_path = config.DATA_DIR / "processed" / "telco_clean.csv"
    if clean_path.exists():
        print(f"[data] Using cleaned dataset -> {clean_path}")
        return pd.read_csv(clean_path)
    print("[data] Cleaned dataset not found; cleaning raw now.")
    return clean_raw(load_data())


def main() -> None:
    print("=" * 70)
    print("WEEK 3  |  MODEL DEVELOPMENT & TRAINING")
    print("=" * 70)

    df = _load_clean()
    X, y = split_X_y(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y,
        random_state=config.RANDOM_STATE)
    print(f"[split] train={len(X_train)}  test={len(X_test)}  "
          f"(stratified, churn rate train={y_train.mean():.3f})")

    # Persist BOTH splits so Week 4 trains/evaluates on the SAME rows
    split_dir = config.DATA_DIR / "processed"
    split_dir.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{config.TARGET: y_train}).to_csv(
        split_dir / "train_split.csv", index=False)
    X_test.assign(**{config.TARGET: y_test}).to_csv(
        split_dir / "test_split.csv", index=False)

    rows = []
    fitted = {}
    for name, factory in modeling.MODEL_FACTORY.items():
        pipe = factory()
        print(f"\n[cv] {name} -- {config.CV_FOLDS}-fold stratified CV...")
        if name == "baseline":
            summary = modeling.cross_validate_model(pipe, X_train, y_train)
        else:
            summary = modeling.cross_validate_model(pipe, X_train, y_train)
        for metric, stats in summary.items():
            print(f"     {metric:<10} "
                  f"test={stats['test_mean']:.3f}±{stats['test_std']:.3f} "
                  f"(train={stats['train_mean']:.3f}, gap={stats['gap']:+.3f})")
            rows.append({"model": name, "metric": metric, **stats})
        pipe.fit(X_train, y_train)
        fitted[name] = pipe

    cv_df = pd.DataFrame(rows)
    cv_path = config.METRICS_DIR / "week3_cv_results.csv"
    cv_df.to_csv(cv_path, index=False)
    print(f"\n[cv] Saved CV results -> {cv_path}")

    # Pick best by ROC-AUC among real models (exclude baseline)
    auc = (cv_df[(cv_df.metric == "roc_auc") & (cv_df.model != "baseline")]
           .set_index("model")["test_mean"])
    best_name = auc.idxmax()
    print(f"\n[select] Best CV model by ROC-AUC: {best_name} "
          f"({auc[best_name]:.3f})")

    best_model = fitted[best_name]
    model_path = config.MODELS_DIR / "best_model.joblib"
    joblib.dump({"name": best_name, "pipeline": best_model}, model_path)
    print(f"[select] Persisted best model -> {model_path}")

    print("\nWeek 3 complete.\n")


if __name__ == "__main__":
    main()
