import copy

import pytest
from fastapi.testclient import TestClient

from api.main import app

HIGH_RISK = {
    "tenure": 1, "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}
LOW_RISK = {
    "tenure": 70, "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
    "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
    "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes",
    "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Two year", "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_ranks_risky_customer_above_loyal_one(client):
    high = client.post("/predict", json=HIGH_RISK).json()
    low = client.post("/predict", json=LOW_RISK).json()
    assert high["churn_probability"] > low["churn_probability"]
    assert high["contact_recommended"] is True
    assert low["contact_recommended"] is False
    assert len(high["top_drivers"]) == 3


def test_unknown_category_is_rejected(client):
    bad = copy.deepcopy(HIGH_RISK)
    bad["Contract"] = "Three year"
    assert client.post("/predict", json=bad).status_code == 422


def test_missing_field_is_rejected(client):
    bad = copy.deepcopy(HIGH_RISK)
    del bad["tenure"]
    assert client.post("/predict", json=bad).status_code == 422


def test_extra_field_is_rejected(client):
    bad = {**HIGH_RISK, "gender": "Male"}
    assert client.post("/predict", json=bad).status_code == 422


def test_inconsistent_internet_fields_are_rejected(client):
    bad = copy.deepcopy(HIGH_RISK)
    bad["InternetService"] = "No"          # mais TechSupport = "No" au lieu de "No internet service"
    assert client.post("/predict", json=bad).status_code == 422


def test_negative_tenure_is_rejected(client):
    bad = {**HIGH_RISK, "tenure": -1}
    assert client.post("/predict", json=bad).status_code == 422
