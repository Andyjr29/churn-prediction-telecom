"""Simulation économique d'une campagne de rétention."""
import numpy as np
import pandas as pd

from src.model_trainer import expected_profit, metrics_at_threshold, reference_profits


def simulate(y_true, proba, threshold, ltv, success_rate, cost_per_contact) -> dict:
    """Résultats d'une campagne qui contacte tous les clients de probabilité >= seuil."""
    m = metrics_at_threshold(y_true, proba, threshold)
    gain = expected_profit(y_true, proba, threshold, ltv, success_rate, cost_per_contact)
    invested = m["contacted"] * cost_per_contact
    returned = m["tp"] * success_rate * ltv
    max_gain = reference_profits(y_true, ltv, success_rate, cost_per_contact)["modèle parfait"]
    return {
        **m,
        "gain": gain,
        "roi": (returned - invested) / invested if invested > 0 else float("nan"),
        "share_of_max": gain / max_gain if max_gain > 0 else float("nan"),
    }


def profit_curve(y_true, proba, ltv, success_rate, cost_per_contact, n_points=101) -> pd.DataFrame:
    """Gain net de la campagne pour chaque seuil de 0 à 1."""
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(proba)
    rows = []
    for thr in np.linspace(0, 1, n_points):
        contacted = p >= thr
        tp = int((contacted & y).sum())
        rows.append({
            "threshold": float(thr),
            "gain": tp * success_rate * ltv - int(contacted.sum()) * cost_per_contact,
        })
    return pd.DataFrame(rows)
