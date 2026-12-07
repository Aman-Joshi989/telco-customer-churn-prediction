import pytest
from fastapi.testclient import TestClient
from app.main import app

HIGH_RISK = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 95.0,
}
LOW_RISK = {**HIGH_RISK, "tenure": 68, "Contract": "Two year", "InternetService": "DSL",
            "OnlineSecurity": "Yes", "TechSupport": "Yes", "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 60.0,
            "TotalCharges": 4080.0}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_metadata_exposes_metrics(client):
    r = client.get("/metadata")
    assert r.status_code == 200
    assert r.json()["metrics"]["test_roc_auc"] > 0.8


def test_predict_shape(client):
    r = client.post("/predict", json=HIGH_RISK)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_band"] in {"low", "medium", "high"}
    assert body["churn"] == (body["churn_probability"] >= body["threshold"])


def test_month_to_month_scores_above_two_year(client):
    """Contract type is the dominant driver, so this ordering must hold."""
    hi = client.post("/predict", json=HIGH_RISK).json()["churn_probability"]
    lo = client.post("/predict", json=LOW_RISK).json()["churn_probability"]
    assert hi > lo, f"expected high-risk {hi} > low-risk {lo}"


def test_batch(client):
    r = client.post("/predict/batch", json={"customers": [HIGH_RISK, LOW_RISK]})
    assert r.status_code == 200
    assert r.json()["count"] == 2


def test_rejects_invalid_category(client):
    bad = {**HIGH_RISK, "Contract": "Three year"}
    assert client.post("/predict", json=bad).status_code == 422


def test_rejects_negative_tenure(client):
    bad = {**HIGH_RISK, "tenure": -5}
    assert client.post("/predict", json=bad).status_code == 422
