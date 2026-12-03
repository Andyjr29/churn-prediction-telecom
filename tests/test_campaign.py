import numpy as np
import pytest

from src.campaign import profit_curve, simulate
from src.model_trainer import expected_profit

Y = np.array([1, 1, 0, 0, 1, 0])
P = np.array([0.9, 0.6, 0.5, 0.2, 0.4, 0.1])


def test_simulate_counts_and_gain():
    s = simulate(Y, P, 0.5, ltv=100, success_rate=0.5, cost_per_contact=10)
    assert (s["tp"], s["fp"], s["fn"]) == (2, 1, 1)
    assert s["contacted"] == 3
    assert s["gain"] == pytest.approx(2 * 50 - 3 * 10)
    assert s["roi"] == pytest.approx((100 - 30) / 30)


def test_profit_curve_matches_expected_profit():
    curve = profit_curve(Y, P, 100, 0.5, 10)
    for thr in [0.0, 0.25, 0.5, 0.75]:
        row = curve.iloc[int(round(thr * 100))]
        assert row["gain"] == pytest.approx(expected_profit(Y, P, row["threshold"], 100, 0.5, 10))


def test_contacting_nobody_costs_nothing():
    s = simulate(Y, P, 0.99, 100, 0.5, 10)
    assert s["contacted"] == 0 and s["gain"] == 0
    assert np.isnan(s["roi"])
