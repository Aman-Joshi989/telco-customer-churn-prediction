import numpy as np, pandas as pd, pytest
from fastapi.testclient import TestClient
from app.main import app
from app.monitoring import population_stability_index, DriftMonitor

BASE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 95.0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_psi_zero_for_identical_distributions():
    s = pd.Series(["A"] * 80 + ["B"] * 20)
    assert population_stability_index(s, s) == pytest.approx(0.0, abs=1e-9)


def test_psi_flags_large_shift():
    ref = pd.Series(["A"] * 90 + ["B"] * 10)
    cur = pd.Series(["A"] * 30 + ["B"] * 70)
    assert population_stability_index(ref, cur) > 0.25


def test_psi_handles_unseen_category():
    ref = pd.Series(["A"] * 50 + ["B"] * 50)
    cur = pd.Series(["A"] * 40 + ["B"] * 40 + ["C"] * 20)
    assert population_stability_index(ref, cur) > 0  # no divide-by-zero


def test_monitor_warms_up_before_reporting(tmp_path):
    m = DriftMonitor(tmp_path / "missing.json")
    assert m.report()["status"] == "disabled"


def test_drift_endpoint_warms_up_then_reports(client):
    r = client.get("/monitoring/drift")
    assert r.status_code == 200
    assert r.json()["status"] in {"warming_up", "ok", "alert", "disabled"}


def test_drift_detected_on_shifted_traffic(client):
    """Send 120 long-tenure two-year customers - the opposite of the reference mix."""
    shifted = {**BASE, "tenure": 70, "Contract": "Two year", "InternetService": "DSL",
               "OnlineSecurity": "Yes", "TechSupport": "Yes", "MonthlyCharges": 25.0,
               "TotalCharges": 1750.0}
    for _ in range(4):
        client.post("/predict/batch", json={"customers": [shifted] * 30})
    body = client.get("/monitoring/drift").json()
    assert body["status"] in {"ok", "alert"}
    assert body["observed"] >= 100
    assert body["prediction_drift"]["current_mean"] < body["prediction_drift"]["reference_mean"]
    assert body["status"] == "alert", f"expected drift alert, got {body['alerts']}"
