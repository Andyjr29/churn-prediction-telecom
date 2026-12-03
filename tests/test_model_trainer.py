import pytest

from src.model_trainer import breakeven_threshold, expected_profit, metrics_at_threshold


def test_breakeven_threshold():
    assert breakeven_threshold(ltv=200, success_rate=0.3, cost_per_contact=20) == pytest.approx(1 / 3)


def test_metrics_at_threshold():
    y = [1, 1, 0, 0]
    p = [0.9, 0.4, 0.6, 0.1]
    m = metrics_at_threshold(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_expected_profit():
    y = [1, 0]
    p = [0.9, 0.8]
    # 2 contactés (coût 40), 1 vrai churner sauvé avec proba 0.5 x 100
    assert expected_profit(y, p, 0.5, ltv=100, success_rate=0.5, cost_per_contact=20) == pytest.approx(50 - 40)


def test_reference_profits():
    from src.model_trainer import reference_profits
    r = reference_profits([1, 0, 0, 0], ltv=100, success_rate=0.5, cost_per_contact=10)
    assert r["tout le monde"] == pytest.approx(50 - 40)
    assert r["modèle parfait"] == pytest.approx(50 - 10)
