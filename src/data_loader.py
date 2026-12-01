"""Chargement et nettoyage minimal du dataset Telco Customer Churn."""
import pandas as pd

from src.config import DATA_RAW, TARGET


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    """Lit le CSV brut sans aucune transformation."""
    return pd.read_csv(path)


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage minimal et sans risque de fuite :
    - TotalCharges : texte -> numérique (les cases vides deviennent NaN)
    - Churn : Yes/No -> 1/0
    L'imputation des NaN est faite plus tard, dans le pipeline.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if df[TARGET].dtype == object:
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    return df
