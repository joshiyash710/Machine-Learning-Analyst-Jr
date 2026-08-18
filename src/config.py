"""
Central configuration: paths, column groups, and project-wide constants.

Keeping every path and column list in one place means Weeks 2-4 all read the
same definitions, so a change here propagates to the whole pipeline.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_DATA_FILE = RAW_DATA_DIR / "telco_customer_churn.csv"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
METRICS_DIR = OUTPUTS_DIR / "metrics"

for _d in (RAW_DATA_DIR, FIGURES_DIR, MODELS_DIR, METRICS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Target and identifier
# --------------------------------------------------------------------------- #
TARGET = "Churn"           # values: "Yes" / "No"  -> encoded to 1 / 0
ID_COLUMN = "customerID"

# --------------------------------------------------------------------------- #
# Column groups (IBM Telco Customer Churn schema)
# --------------------------------------------------------------------------- #
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# --------------------------------------------------------------------------- #
# Reproducibility and split settings
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.20           # hold-out test fraction
CV_FOLDS = 5               # k for stratified k-fold cross-validation
