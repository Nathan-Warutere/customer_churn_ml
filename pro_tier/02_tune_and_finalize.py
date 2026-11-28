"""
Pro tier: hyperparameter-tune the best mastery-tier model (gradient
boosting), evaluate it on a genuinely held-out test set (never touched
during tuning), compute permutation feature importance, and persist the
final pipeline for serving.

Run from project root:
    python3 pro_tier/02_tune_and_finalize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import RocCurveDisplay, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from churn_ml.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, get_X_y, load_data
from churn_ml.pipeline import build_pipeline

PARAM_GRID = {
    "model__n_estimators": [100, 200],
    "model__learning_rate": [0.05, 0.1],
    "model__max_depth": [2, 3],
}


def main() -> None:
    df = load_data()
    X, y = get_X_y(df)

    # Held-out test set: NEVER used for tuning, only for final evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} customers | Held-out test: {len(X_test)} customers\n")

    pipeline = build_pipeline(GradientBoostingClassifier(random_state=42))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = GridSearchCV(pipeline, PARAM_GRID, scoring="roc_auc", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)

    print(f"Best CV ROC-AUC (train folds only): {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}\n")

    best_model = search.best_estimator_
    test_proba = best_model.predict_proba(X_test)[:, 1]
    test_preds = best_model.predict(X_test)
    test_auc = roc_auc_score(y_test, test_proba)

    print(f"Held-out test ROC-AUC: {test_auc:.4f}\n")
    print(classification_report(y_test, test_preds, target_names=["stayed", "churned"]))

    Path("reports").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    # Confusion matrix + ROC curve on the real held-out set
    cm = confusion_matrix(y_test, test_preds)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title("Confusion matrix (held-out test set)")
    axes[0].set_xticks([0, 1], ["stayed", "churned"])
    axes[0].set_yticks([0, 1], ["stayed", "churned"])
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, cm[i, j], ha="center", va="center")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    RocCurveDisplay.from_predictions(y_test, test_proba, ax=axes[1])
    axes[1].set_title(f"ROC curve (AUC = {test_auc:.3f})")
    plt.tight_layout()
    plt.savefig("reports/evaluation_plots.png", dpi=150)
    plt.close()

    # Permutation importance -- model-agnostic, computed on real held-out data
    perm = permutation_importance(best_model, X_test, y_test, n_repeats=10,
                                   random_state=42, scoring="roc_auc", n_jobs=-1)
    feature_names = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    importance_order = np.argsort(perm.importances_mean)[::-1][:10]

    plt.figure(figsize=(7, 5))
    plt.barh(
        [feature_names[i] for i in importance_order][::-1],
        perm.importances_mean[importance_order][::-1],
        xerr=perm.importances_std[importance_order][::-1],
    )
    plt.xlabel("Permutation importance (drop in ROC-AUC)")
    plt.title("Top 10 features by permutation importance (held-out test set)")
    plt.tight_layout()
    plt.savefig("reports/feature_importance.png", dpi=150)
    plt.close()

    joblib.dump(best_model, "models/churn_model.joblib")

    report = {
        "best_params": search.best_params_,
        "cv_roc_auc": round(float(search.best_score_), 4),
        "held_out_test_roc_auc": round(float(test_auc), 4),
        "top_features_by_permutation_importance": [
            {"feature": feature_names[i], "importance": round(float(perm.importances_mean[i]), 5)}
            for i in importance_order
        ],
    }
    with open("reports/final_model_report.json", "w") as fh:
        json.dump(report, fh, indent=2)

    print("\nSaved: models/churn_model.joblib, reports/evaluation_plots.png, "
          "reports/feature_importance.png, reports/final_model_report.json")


if __name__ == "__main__":
    main()
