"""
Entry tier: a minimal, honest baseline for customer churn prediction.

No pipelines, no tuning -- just: load real data, encode a handful of
features, fit logistic regression, report accuracy. This tier exists to
show the simplest version works end-to-end before adding complexity in
the mastery and pro tiers.

Run: python3 entry_tier/01_baseline_model.py
"""
from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_PATH = "data/raw/telco_churn.csv"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} real customer records, {df.shape[1]} columns")
    print(f"Churn rate: {(df['Churn'] == 'Yes').mean():.1%}\n")

    # Minimal feature set: a handful of obviously relevant, easy-to-encode columns
    features = ["tenure", "MonthlyCharges", "Contract", "PaymentMethod", "SeniorCitizen"]
    df = df[features + ["Churn"]].copy()

    for col in ["Contract", "PaymentMethod"]:
        df[col] = LabelEncoder().fit_transform(df[col])

    X = df[features]
    y = (df["Churn"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print(f"Test accuracy: {accuracy_score(y_test, preds):.3f}\n")
    print(classification_report(y_test, preds, target_names=["stayed", "churned"]))


if __name__ == "__main__":
    main()
