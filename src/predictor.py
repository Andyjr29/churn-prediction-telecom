"""Inférence : probabilité de départ, décision au seuil de rentabilité et raisons principales."""
import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.explainability import aggregate_shap, top_drivers


class ChurnPredictor:
    """Charge le pipeline sauvegardé et explique chaque score.

    Les contributions sont exactes pour une régression logistique :
    coefficient x (valeur du client - moyenne de la base d'entraînement).
    """

    def __init__(self, model_dir=MODELS_DIR):
        model_dir = Path(model_dir)
        self.pipeline = joblib.load(model_dir / "churn_pipeline.joblib")
        self.card = json.loads((model_dir / "model_card.json").read_text(encoding="utf-8"))
        means = json.loads((model_dir / "background_means.json").read_text(encoding="utf-8"))

        self.prep = self.pipeline.named_steps["prep"]
        self.model = self.pipeline.named_steps["model"]
        self.threshold = float(self.card["threshold_breakeven"])
        self.input_columns = list(self.card["input_columns"])
        self._means = pd.Series(means)

        expected = set(self.prep.get_feature_names_out())
        if set(self._means.index) != expected:
            raise ValueError("background_means.json ne correspond pas aux colonnes du modèle")

    def _transform(self, record: dict) -> pd.DataFrame:
        return self.prep.transform(pd.DataFrame([record])[self.input_columns])

    def contributions(self, record: dict):
        """Retourne (colonnes transformées, contribution de chaque colonne en log-odds)."""
        Xt = self._transform(record)
        centered = Xt.iloc[0].to_numpy() - self._means[Xt.columns].to_numpy()
        return Xt, self.model.coef_[0] * centered

    def base_logit(self, columns) -> float:
        """Score (log-odds) d'un client moyen."""
        return float(self.model.intercept_[0] + (self.model.coef_[0] * self._means[columns].to_numpy()).sum())

    def predict(self, record: dict, top_k: int = 3) -> dict:
        Xt = self._transform(record)
        proba = float(self.model.predict_proba(Xt)[0, 1])

        _, contrib = self.contributions(record)
        by_variable = aggregate_shap(contrib.reshape(1, -1), Xt.columns, self.input_columns).iloc[0]
        drivers = [
            {
                "feature": name,
                "value": record[name],
                "contribution": round(value, 4),
                "effect": "increases_risk" if value > 0 else "decreases_risk",
            }
            for name, value in top_drivers(by_variable, top_k)
        ]
        return {
            "churn_probability": round(proba, 4),
            "threshold": self.threshold,
            "contact_recommended": proba >= self.threshold,
            "top_drivers": drivers,
        }
