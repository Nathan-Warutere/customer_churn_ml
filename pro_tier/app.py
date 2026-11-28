"""
Pro tier: a minimal FastAPI service wrapping the trained, persisted
churn-prediction pipeline. Demonstrates the model is actually deployable,
not just a notebook artifact.

Run:
    uvicorn pro_tier.app:app --reload
Then POST a customer record to /predict (see tests/test_api.py for an
example payload).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(__file__).parent.parent / "models" / "churn_model.joblib"

app = FastAPI(title="Customer Churn Prediction API", version="0.1.0")

_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not found. Run pro_tier/02_tune_and_finalize.py first.",
            )
        _model = joblib.load(MODEL_PATH)
    return _model


class CustomerRecord(BaseModel):
    tenure: int = Field(..., ge=0, description="Months as a customer")
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float = Field(..., ge=0)
    gender: str
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "tenure": 1, "MonthlyCharges": 29.85, "TotalCharges": 29.85,
            "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
            "Dependents": "No", "PhoneService": "No",
            "MultipleLines": "No phone service", "InternetService": "DSL",
            "OnlineSecurity": "No", "OnlineBackup": "Yes",
            "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "No", "StreamingMovies": "No",
            "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
        }
    })


class ChurnPrediction(BaseModel):
    churn_probability: float
    will_churn: bool


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict", response_model=ChurnPrediction)
def predict(customer: CustomerRecord) -> ChurnPrediction:
    model = get_model()
    row = pd.DataFrame([customer.model_dump()])
    proba = float(model.predict_proba(row)[0, 1])
    return ChurnPrediction(churn_probability=round(proba, 4), will_churn=proba >= 0.5)
