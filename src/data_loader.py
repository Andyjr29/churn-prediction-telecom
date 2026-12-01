"""Chargement, nettoyage minimal et découpage du dataset Telco Customer Churn."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_RAW, RANDOM_STATE, TARGET, TEST_SIZE


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    """Lit le CSV brut sans aucune transformation."""
    return pd.read_csv(path)


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage minimal et sans risque de fuite :
    - TotalCharges : texte -> numérique (les cases vides deviennent NaN)
    - Churn : Yes/No -> 1/0
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if df[TARGET].dtype == object:
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    return df


def get_train_test(df: pd.DataFrame):
    """Découpe stratifiée train/test, à faire AVANT tout apprentissage.
    Retourne X_train, X_test, y_train, y_test.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
