"""
Helper to check for / instruct downloading the real Telco Customer Churn data.

The dataset cannot be redistributed here, so this script only tells you where
to place it. The pipeline works WITHOUT it (a synthetic fallback is generated),
but for the real deliverable download the Kaggle CSV.

Kaggle: "Telco Customer Churn" by BlastChar
  https://www.kaggle.com/datasets/blastchar/telco-customer-churn
IBM sample source:
  WA_Fn-UseC_-Telco-Customer-Churn.csv

Save it as:  data/raw/telco_customer_churn.csv
"""
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "telco_customer_churn.csv"

if TARGET.exists():
    print(f"[ok] Real dataset present: {TARGET}")
else:
    print("[missing] Real dataset not found.")
    print("Download the IBM Telco Customer Churn CSV from Kaggle:")
    print("  https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
    print(f"and save it as:\n  {TARGET}")
    print("\nUntil then, the pipeline auto-generates a synthetic dataset with "
          "the same schema, so all week scripts still run.")
