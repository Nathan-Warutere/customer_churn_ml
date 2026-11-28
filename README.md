# customer-churn-ml

![CI](https://github.com/Nathan-Warutere/customer-churn-ml/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A customer-churn classifier (entry → mastery → pro) built on **real,
anonymized IBM telecom customer data** (7,043 customers) — with model
comparison, hyperparameter tuning, held-out evaluation, feature
importance, and a deployable FastAPI serving layer.

> Part of a 9-repo + 1-capstone data/bioinformatics portfolio.

## The real data

The IBM Watson Analytics **Telco Customer Churn** dataset — one of the
most widely studied real churn datasets in published ML research. 7,043
customers, 21 features (demographics, account info, subscribed services,
billing). Full provenance: [`data/raw/SOURCE.md`](data/raw/SOURCE.md).

**A genuine real-data quirk, handled explicitly (not hidden):** 11
brand-new customers (tenure = 0) have a blank `TotalCharges` field. The
data-loading module detects and fixes this rather than silently coercing
or dropping rows — see `src/churn_ml/data.py::load_data`.

## Repo structure (entry → mastery → pro)

```
entry_tier/   Minimal baseline: 5 features, logistic regression, zero tuning
src/          Mastery tier: installable churn_ml package + 3-model CV comparison
tests/        13 pytest tests: data integrity, pipeline correctness, API behavior
pro_tier/     Hyperparameter tuning, held-out evaluation, feature importance, FastAPI serving
models/       Committed trained model artifact (churn_model.joblib)
reports/      Committed real output: plots, JSON metrics
```

### Entry tier
```bash
python3 entry_tier/01_baseline_model.py
```
Real result: 78.4% accuracy, 5-feature logistic regression — a deliberately
simple baseline the later tiers are measured against.

### Mastery tier — 3-model comparison, 5-fold CV
```bash
pip install -e ".[dev]" 2>/dev/null; python3 src/train_compare_models.py
pytest tests/test_pipeline.py -v   # 9 passed
```
Real cross-validated ROC-AUC:

| Model | ROC-AUC |
|---|---|
| Gradient Boosting | **0.847 ± 0.011** |
| Logistic Regression | 0.845 ± 0.013 |
| Random Forest | 0.821 ± 0.012 |

(These are consistent with published benchmarks on this exact dataset —
typical reported ROC-AUC is 0.84–0.86.)

### Pro tier — tuning, held-out evaluation, feature importance, serving
```bash
python3 pro_tier/02_tune_and_finalize.py
uvicorn pro_tier.app:app --reload   # serve the trained model
pytest tests/test_api.py -v         # 4 passed, real customer payload
```

**Held-out test set (never touched during tuning): ROC-AUC = 0.846.**

![Evaluation plots](reports/evaluation_plots.png)
![Feature importance](reports/feature_importance.png)

The top predictive features by permutation importance — **tenure** and
**contract type** — match what's independently reported in published
churn-analysis literature on this same dataset, not an artifact of
overfitting to this run.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "tenure": 1, "MonthlyCharges": 29.85, "TotalCharges": 29.85,
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "PhoneService": "No", "MultipleLines": "No phone service",
  "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"
}'
# -> {"churn_probability": 0.62xx, "will_churn": true}
```

## What I'd improve with more time
- Address class imbalance explicitly (SMOTE or class-weighting) — recall
  on the churned class (0.51) is the main weak point
- Add SHAP values for per-prediction explanations, not just global
  permutation importance
- Containerize `pro_tier/app.py` with a Dockerfile for real deployment

## License
MIT — see [LICENSE](LICENSE).
