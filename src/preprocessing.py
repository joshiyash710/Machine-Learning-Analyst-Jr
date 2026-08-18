"""
Data cleaning + preprocessing pipeline (Week 2 implementation).

Two layers:
  1. ``clean_raw`` -- deterministic, dataset-specific fixes applied ONCE
     (type coercion, blank handling, target encoding). Documented so it is
     fully replicable.
  2. ``build_preprocessor`` -- an sklearn ColumnTransformer that is fitted
     INSIDE cross-validation (imputation + scaling + one-hot encoding), which
     prevents leakage from validation folds into training.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


# --------------------------------------------------------------------------- #
# Layer 1: deterministic cleaning
# --------------------------------------------------------------------------- #
def clean_raw(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Apply dataset-specific fixes and return a tidy DataFrame.

    Steps (documented for reproducibility):
      1. Drop the ``customerID`` identifier (no predictive value).
      2. Coerce ``TotalCharges`` from string to numeric; blank strings
         (tenure == 0 customers) become NaN.
      3. Impute those NaNs with 0 -- a brand-new customer has not been
         charged a total yet, so 0 is the semantically correct value.
      4. Map ``SeniorCitizen`` 0/1 to a categorical for consistent encoding.
      5. Encode the target ``Churn`` Yes/No -> 1/0.
      6. Drop exact duplicate rows.
    """
    df = df.copy()
    n_start = len(df)

    if config.ID_COLUMN in df.columns:
        df = df.drop(columns=[config.ID_COLUMN])

    # 2 + 3: TotalCharges -> numeric, blanks -> NaN -> 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_blank = int(df["TotalCharges"].isna().sum())
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # 4: SeniorCitizen numeric flag -> readable category
    if df["SeniorCitizen"].dtype != object:
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # 5: target encoding
    df[config.TARGET] = (df[config.TARGET].astype(str).str.strip()
                         .map({"Yes": 1, "No": 0}).astype(int))

    # 6: duplicates
    n_dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    if verbose:
        print(f"[clean] rows {n_start} -> {len(df)} "
              f"(dropped {n_dupes} duplicates)")
        print(f"[clean] TotalCharges blanks coerced to 0: {n_blank}")
        print(f"[clean] churn rate: {df[config.TARGET].mean():.4f}")
    return df


# --------------------------------------------------------------------------- #
# Layer 2: leakage-safe transformer for modelling
# --------------------------------------------------------------------------- #
def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer: median-impute + scale numerics, one-hot categoricals.

    Fitted within each CV fold / on train only, so validation and test data
    never influence the imputation statistics or encoder vocabulary.
    """
    numeric_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(transformers=[
        ("num", numeric_pipe, config.NUMERIC_FEATURES),
        ("cat", categorical_pipe, config.CATEGORICAL_FEATURES),
    ])


def split_X_y(df: pd.DataFrame):
    """Split a cleaned DataFrame into feature matrix X and target vector y."""
    X = df[config.ALL_FEATURES].copy()
    y = df[config.TARGET].copy()
    return X, y
