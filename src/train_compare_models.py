"""
Mastery tier: compare three real classifiers via stratified 5-fold CV on
real customer data, using a single shared preprocessing pipeline so the
comparison is fair (same train/test splits, same feature encoding).

Run from project root:
    python3 src/train_compare_models.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).parent))
from churn_ml.data import get_X_y, load_data
from churn_ml.pipeline import build_pipeline

MODELS = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "gradient_boosting": GradientBoostingClassifier(random_state=42),
}


def main() -> None:
    df = load_data()
    X, y = get_X_y(df)
    print(f"{len(X)} real customers, churn rate {y.mean():.1%}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in MODELS.items():
        pipeline = build_pipeline(model)
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        results[name] = {"mean_roc_auc": round(float(np.mean(scores)), 4),
                          "std_roc_auc": round(float(np.std(scores)), 4)}
        print(f"{name:<20} ROC-AUC = {np.mean(scores):.4f} +/- {np.std(scores):.4f}")

    best = max(results, key=lambda k: results[k]["mean_roc_auc"])
    print(f"\nBest model by mean ROC-AUC: {best}")

    Path("reports").mkdir(exist_ok=True)
    with open("reports/model_comparison.json", "w") as fh:
        json.dump({"results": results, "best_model": best}, fh, indent=2)
    print("Saved: reports/model_comparison.json")


if __name__ == "__main__":
    main()
