import pandas as pd
import pytest

from src.explainability import aggregate_shap, origin_variable, top_drivers

RAW = ["tenure", "Contract", "InternetService", "Partner"]


def test_origin_variable():
    assert origin_variable("Contract_Month-to-month", RAW) == "Contract"
    assert origin_variable("InternetService_Fiber optic", RAW) == "InternetService"
    assert origin_variable("Partner_Yes", RAW) == "Partner"
    assert origin_variable("tenure", RAW) == "tenure"


def test_aggregate_shap_sums_by_variable():
    values = [[0.5, 0.2, -0.1, 0.3]]
    names = ["tenure", "Contract_One year", "Contract_Two year", "Partner_Yes"]
    agg = aggregate_shap(values, names, RAW)
    assert agg.loc[0, "Contract"] == pytest.approx(0.1)
    assert agg.loc[0, "tenure"] == pytest.approx(0.5)


def test_top_drivers():
    s = pd.Series({"a": 0.1, "b": -0.9, "c": 0.4})
    assert [n for n, _ in top_drivers(s, 2)] == ["b", "c"]
