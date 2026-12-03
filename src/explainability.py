"""Lecture des contributions SHAP à l'échelle des variables d'origine."""
import numpy as np
import pandas as pd


def origin_variable(column: str, raw_features) -> str:
    """Retrouve la variable d'origine d'une colonne après encodage one-hot.
    Ex. 'Contract_Month-to-month' -> 'Contract'."""
    matches = [f for f in raw_features if column == f or column.startswith(f + "_")]
    return max(matches, key=len) if matches else column


def aggregate_shap(shap_values, feature_names, raw_features) -> pd.DataFrame:
    """Somme les contributions des colonnes issues d'une même variable.
    Retourne un tableau clients x variables d'origine (en log-odds)."""
    values = pd.DataFrame(np.asarray(shap_values), columns=list(feature_names))
    groups = {c: origin_variable(c, raw_features) for c in values.columns}
    return values.T.groupby(groups).sum().T


def top_drivers(contributions: pd.Series, k: int = 3) -> list:
    """Les k variables qui pèsent le plus (en valeur absolue) pour un client."""
    order = contributions.abs().sort_values(ascending=False).index[:k]
    return [(name, float(contributions[name])) for name in order]
