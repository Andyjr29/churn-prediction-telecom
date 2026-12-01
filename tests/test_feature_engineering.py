import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import MODEL_FEATURES, add_features, build_preprocessor


@pytest.fixture
def sample():
    return pd.DataFrame({
        "customerID": ["A", "B", "C"],
        "gender": ["Male", "Female", "Male"],
        "SeniorCitizen": [0, 1, 0],
        "Partner": ["Yes", "No", "No"],
        "Dependents": ["No", "No", "No"],
        "tenure": [0, 10, 40],
        "PhoneService": ["Yes", "Yes", "No"],
        "MultipleLines": ["No", "Yes", "No phone service"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["Yes", "No", "No internet service"],
        "OnlineBackup": ["No", "No", "No internet service"],
        "DeviceProtection": ["No", "Yes", "No internet service"],
        "TechSupport": ["No", "No", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "Yes", "No internet service"],
        "Contract": ["Two year", "Month-to-month", "One year"],
        "PaperlessBilling": ["Yes", "Yes", "No"],
        "PaymentMethod": ["Credit card (automatic)", "Electronic check", "Mailed check"],
        "MonthlyCharges": [50.0, 90.0, 20.0],
        "TotalCharges": [np.nan, 800.0, 800.0],
    })


def test_total_charges_zero_when_no_tenure(sample):
    out = add_features(sample)
    assert out.loc[0, "TotalCharges"] == 0.0


def test_n_services_counts_internet(sample):
    out = add_features(sample)
    # ligne A : PhoneService + OnlineSecurity + internet (DSL) = 3
    assert out.loc[0, "n_services"] == 3
    # ligne C : PhoneService = "No", pas d'internet = 0
    assert out.loc[2, "n_services"] == 0


def test_charge_gap(sample):
    out = add_features(sample)
    assert out.loc[0, "charge_gap"] == 0.0               # tenure 0
    assert out.loc[1, "charge_gap"] == pytest.approx(90.0 - 80.0)


def test_auto_payment_and_new_customer(sample):
    out = add_features(sample)
    assert out["auto_payment"].tolist() == [1, 0, 0]
    assert out["is_new_customer"].tolist() == [1, 0, 0]


def test_dropped_columns(sample):
    out = add_features(sample)
    assert "customerID" not in out.columns
    assert "gender" not in out.columns


def test_preprocessor_outputs_numeric_without_nan(sample):
    X = add_features(sample)[MODEL_FEATURES]
    out = build_preprocessor().fit_transform(X)
    assert out.shape[0] == 3
    assert not out.isna().any().any()
