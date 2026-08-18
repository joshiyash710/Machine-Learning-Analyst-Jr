"""
Week 2 runner: data exploration & preprocessing.

Run from the repository root:
    python week2_data_exploration/run_eda.py

Outputs:
    * outputs/figures/01..05_*.png  -- EDA visualisations
    * outputs/metrics/week2_data_quality.csv -- per-column quality report
    * data/processed/telco_clean.csv -- cleaned analysable dataset
    * console summary of key EDA findings
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the `src` package importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config, eda
from src.data import load_data
from src.preprocessing import clean_raw


def main() -> None:
    print("=" * 70)
    print("WEEK 2  |  DATA EXPLORATION & PREPROCESSING")
    print("=" * 70)

    # 1. Load ------------------------------------------------------------- #
    raw = load_data()

    # 2. Data-quality report BEFORE cleaning ------------------------------ #
    quality = eda.data_quality_summary(raw)
    quality_path = config.METRICS_DIR / "week2_data_quality.csv"
    quality.to_csv(quality_path, index=False)
    print("\n[EDA] Data-quality report (pre-clean):")
    print(quality.to_string(index=False))
    print(f"\n[EDA] Saved quality report -> {quality_path}")

    # 3. Clean ------------------------------------------------------------ #
    print("\n[Clean] Applying deterministic cleaning steps...")
    clean = clean_raw(raw)

    processed_dir = config.DATA_DIR / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    clean_path = processed_dir / "telco_clean.csv"
    clean.to_csv(clean_path, index=False)
    print(f"[Clean] Saved cleaned dataset -> {clean_path}")

    # 4. EDA figures ------------------------------------------------------ #
    print("\n[EDA] Generating figures...")
    figs = eda.run_full_eda(clean)
    for f in figs:
        print(f"       saved {f}")

    # 5. Headline findings ------------------------------------------------ #
    print("\n[EDA] Key findings:")
    print(f"   * Churn rate: {clean[config.TARGET].mean():.1%}")
    by_contract = clean.groupby("Contract")[config.TARGET].mean().sort_values()
    print("   * Churn by contract type:")
    for k, v in by_contract.items():
        print(f"       - {k:<16}: {v:.1%}")
    corr = clean[config.NUMERIC_FEATURES + [config.TARGET]].corr()[config.TARGET]
    print("   * Numeric correlation with churn:")
    for k, v in corr.drop(config.TARGET).items():
        print(f"       - {k:<14}: {v:+.3f}")

    print("\nWeek 2 complete.\n")


if __name__ == "__main__":
    main()
