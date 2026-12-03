import numpy as np
import pytest

from src.predictor import ChurnPredictor

HIGH_RISK = {
    "tenure": 1, "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}


@pytest.fixture(scope="module")
def predictor():
    return ChurnPredictor()


def test_contributions_add_up_to_model_score(predictor):
    Xt, contrib = predictor.contributions(HIGH_RISK)
    logit = predictor.model.decision_function(Xt)[0]
    assert predictor.base_logit(Xt.columns) + contrib.sum() == pytest.approx(logit, abs=1e-6)


def test_predict_output_shape(predictor):
    out = predictor.predict(HIGH_RISK)
    assert 0 <= out["churn_probability"] <= 1
    assert len(out["top_drivers"]) == 3
    assert out["contact_recommended"] == (out["churn_probability"] >= out["threshold"])


def test_drivers_sorted_by_weight(predictor):
    drivers = predictor.predict(HIGH_RISK)["top_drivers"]
    weights = [abs(d["contribution"]) for d in drivers]
    assert weights == sorted(weights, reverse=True)
