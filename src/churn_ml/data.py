"""Data loading and cleaning for the real IBM Telco Customer Churn dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET_COL = "Churn"
ID_COL = "customerID"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def load_data(path: str | Path = "data/raw/telco_churn.csv") -> pd.DataFrame:
    """Load the raw CSV and fix a known real-world data-quality issue:
    11 brand-new customers (tenure == 0) have a blank TotalCharges field
    instead of a numeric value, which breaks numeric parsing if ignored.
    """
    df = pd.read_csv(path)

    # TotalCharges is read as a string because of the 11 blank entries;
    # coerce to numeric and fill with 0 (consistent with tenure == 0, i.e.
    # these customers have not yet been billed).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = df["TotalCharges"].isna().sum()
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    if n_missing:
        print(f"[data] Fixed {n_missing} blank TotalCharges values (new customers, tenure=0)")

    return df


def get_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned dataframe into features (X) and binary target (y)."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = (df[TARGET_COL] == "Yes").astype(int)
    return X, y
