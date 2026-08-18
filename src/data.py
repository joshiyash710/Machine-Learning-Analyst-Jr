"""
Data loading.

Real project data is the IBM "Telco Customer Churn" dataset (7,043 customers).
Place the Kaggle CSV at ``data/raw/telco_customer_churn.csv`` and it will be
used automatically. If that file is absent, :func:`load_data` generates a
statistically similar SYNTHETIC dataset with the identical schema so the whole
pipeline (Weeks 2-4) runs end-to-end without any external download.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def load_data(verbose: bool = True) -> pd.DataFrame:
    """Return the raw churn DataFrame (real file if present, else synthetic)."""
    if config.RAW_DATA_FILE.exists():
        df = pd.read_csv(config.RAW_DATA_FILE)
        if verbose:
            print(f"[data] Loaded REAL dataset: {config.RAW_DATA_FILE} "
                  f"({df.shape[0]} rows x {df.shape[1]} cols)")
    else:
        df = generate_synthetic_churn(n=7043, seed=config.RANDOM_STATE)
        if verbose:
            print("[data] Real CSV not found -> generated SYNTHETIC dataset "
                  f"({df.shape[0]} rows x {df.shape[1]} cols).")
            print("       To use real data, download the IBM Telco Customer "
                  "Churn CSV from Kaggle and save it as:")
            print(f"       {config.RAW_DATA_FILE}")
    return df


# --------------------------------------------------------------------------- #
# Synthetic generator (mirrors the real schema + realistic churn drivers)
# --------------------------------------------------------------------------- #
def generate_synthetic_churn(n: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Create a Telco-like dataset where churn depends on tenure, contract,
    charges and support add-ons -- the same drivers seen in the real data."""
    rng = np.random.default_rng(seed)

    def choice(options, p=None):
        return rng.choice(options, size=n, p=p)

    gender = choice(["Male", "Female"])
    senior = choice([0, 1], p=[0.84, 0.16])
    partner = choice(["Yes", "No"], p=[0.48, 0.52])
    dependents = choice(["Yes", "No"], p=[0.30, 0.70])

    tenure = rng.integers(0, 73, size=n)  # months

    phone = choice(["Yes", "No"], p=[0.90, 0.10])
    multiple = np.where(
        phone == "No", "No phone service",
        choice(["Yes", "No"], p=[0.42, 0.58]),
    )
    internet = choice(["DSL", "Fiber optic", "No"], p=[0.34, 0.44, 0.22])

    def addon():
        raw = choice(["Yes", "No"], p=[0.5, 0.5])
        return np.where(internet == "No", "No internet service", raw)

    online_sec = addon()
    online_bkp = addon()
    device_prot = addon()
    tech_support = addon()
    streaming_tv = addon()
    streaming_mv = addon()

    contract = choice(["Month-to-month", "One year", "Two year"],
                      p=[0.55, 0.21, 0.24])
    paperless = choice(["Yes", "No"], p=[0.59, 0.41])
    payment = choice(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # Monthly charges driven by internet tier + add-ons
    base = np.where(internet == "Fiber optic", 70.0,
                    np.where(internet == "DSL", 45.0, 20.0))
    addon_cost = sum((col == "Yes").astype(float) * rng.uniform(4, 9, n)
                     for col in [online_sec, online_bkp, device_prot,
                                 tech_support, streaming_tv, streaming_mv])
    monthly = np.round(base + addon_cost + rng.normal(0, 4, n), 2).clip(18, 120)
    total = np.round(monthly * np.maximum(tenure, 1)
                     + rng.normal(0, 25, n), 2).clip(0, None)

    # --- Churn probability from a logistic combination of real drivers ----- #
    z = (
        -1.0
        + 1.7 * (contract == "Month-to-month")
        - 0.9 * (contract == "Two year")
        + 0.9 * (internet == "Fiber optic")
        + 0.6 * (payment == "Electronic check")
        - 0.04 * tenure
        + 0.012 * (monthly - monthly.mean())
        - 0.5 * (tech_support == "Yes")
        - 0.4 * (online_sec == "Yes")
        + 0.3 * senior
    )
    prob = 1.0 / (1.0 + np.exp(-z))
    churn = np.where(rng.random(n) < prob, "Yes", "No")

    df = pd.DataFrame({
        config.ID_COLUMN: [f"{i:04d}-SYNTH" for i in range(n)],
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_sec,
        "OnlineBackup": online_bkp,
        "DeviceProtection": device_prot,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_mv,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        config.TARGET: churn,
    })

    # Inject realistic data-quality issues so Week 2 cleaning has real work:
    #  * 11 blank TotalCharges (as in the real dataset, tenure == 0 rows)
    #  * TotalCharges stored as string with some blanks
    blank_idx = rng.choice(np.where(tenure == 0)[0],
                           size=min(11, int((tenure == 0).sum())),
                           replace=False)
    df["TotalCharges"] = df["TotalCharges"].astype(object)
    df.loc[blank_idx, "TotalCharges"] = " "
    df["TotalCharges"] = df["TotalCharges"].astype(str)

    return df


if __name__ == "__main__":  # quick smoke test
    d = load_data()
    print(d.head())
    print("\nChurn rate:", (d[config.TARGET] == "Yes").mean().round(4))
