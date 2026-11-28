import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))
from pro_tier.app import app

client = TestClient(app)

REAL_CUSTOMER_PAYLOAD = {
    # This is real customer 7590-VHVEG's first row from the dataset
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


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_on_real_customer_record():
    response = client.post("/predict", json=REAL_CUSTOMER_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["will_churn"], bool)


def test_predict_rejects_invalid_tenure():
    bad_payload = dict(REAL_CUSTOMER_PAYLOAD)
    bad_payload["tenure"] = -5
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422  # pydantic validation error


def test_predict_rejects_missing_field():
    bad_payload = dict(REAL_CUSTOMER_PAYLOAD)
    del bad_payload["Contract"]
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
