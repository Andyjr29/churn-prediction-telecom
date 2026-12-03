"""Pipelines, validation croisée, seuils de décision et valeur métier."""
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.feature_engineering import build_preprocessor


def build_pipeline(model, exclude=()) -> Pipeline:
    """Préprocesseur + modèle : tout est ajusté ensemble, fold par fold."""
    return Pipeline([("prep", build_preprocessor(exclude)), ("model", model)])


def _cv(n_splits=5):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def cv_scores(pipe, X, y, n_splits=5) -> dict:
    """PR-AUC et ROC-AUC en validation croisée stratifiée (moyenne, écart-type)."""
    res = cross_validate(
        pipe, X, y, cv=_cv(n_splits), n_jobs=-1,
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
    )
    return {
        "pr_auc": res["test_pr_auc"].mean(), "pr_auc_std": res["test_pr_auc"].std(),
        "roc_auc": res["test_roc_auc"].mean(), "roc_auc_std": res["test_roc_auc"].std(),
    }


def oof_proba(pipe, X, y, n_splits=5) -> np.ndarray:
    """Probabilités « out-of-fold » : chaque client est scoré par un modèle
    qui ne l'a jamais vu. Sert à choisir un seuil SANS toucher au test."""
    return cross_val_predict(pipe, X, y, cv=_cv(n_splits), method="predict_proba",
                             n_jobs=-1)[:, 1]


def metrics_at_threshold(y_true, proba, threshold) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"threshold": float(threshold), "precision": precision, "recall": recall,
            "f1": f1, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "contacted": int(tp + fp)}


def threshold_for_recall(y_true, proba, min_recall=0.80) -> float:
    """Plus haut seuil qui garantit au moins `min_recall` (donc le moins de fausses alertes)."""
    _, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = np.where(recall[:-1] >= min_recall)[0]
    return float(thresholds[ok[-1]]) if len(ok) else float(thresholds[0])


def breakeven_threshold(ltv, success_rate, cost_per_contact) -> float:
    """Contacter un client si p x succès x LTV > coût => p > coût / (succès x LTV).
    Valable seulement avec des probabilités bien calibrées."""
    return cost_per_contact / (success_rate * ltv)


def expected_profit(y_true, proba, threshold, ltv, success_rate, cost_per_contact) -> float:
    """Gain net d'une campagne : clients sauvés x LTV - coût de tous les contacts."""
    m = metrics_at_threshold(y_true, proba, threshold)
    return m["tp"] * success_rate * ltv - m["contacted"] * cost_per_contact


def reference_profits(y_true, ltv, success_rate, cost_per_contact) -> dict:
    """Gains de référence pour situer le modèle :
    - personne : aucune campagne
    - tout le monde : on contacte toute la base
    - parfait : on ne contacte que les vrais futurs partants
    """
    y_true = np.asarray(y_true)
    n, n_churn = len(y_true), int(y_true.sum())
    gain_per_saved = success_rate * ltv
    return {
        "personne": 0.0,
        "tout le monde": n_churn * gain_per_saved - n * cost_per_contact,
        "modèle parfait": n_churn * (gain_per_saved - cost_per_contact),
    }
