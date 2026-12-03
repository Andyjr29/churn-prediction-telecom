"""Features métier et préprocesseur scikit-learn.

Deux niveaux, pour éviter toute fuite de données :
- add_features() : transformations sans apprentissage (règles déterministes
  ligne par ligne), applicables avant le split.
- build_preprocessor() : transformations qui apprennent des statistiques
  (médiane, moyenne, catégories) : à ajuster UNIQUEMENT sur le train.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SERVICE_COLS = [
    "PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
PROTECTION_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
DROP_COLS = ["customerID", "gender"]

NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges", "charge_gap",
    "n_services", "n_protection",
]
BINARY_FEATURES = ["SeniorCitizen", "auto_payment", "is_new_customer"]
CATEGORICAL_FEATURES = [
    "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
MODEL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# Features construites à la main : testées en ablation (étapes 5 et 6), aucun gain mesuré
ENGINEERED_FEATURES = [
    "n_services", "n_protection", "charge_gap", "auto_payment", "is_new_customer",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les features métier. Ne lit jamais la cible."""
    df = df.copy()

    # Client sans ancienneté : rien n'a encore été facturé -> TotalCharges = 0
    no_bill_yet = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[no_bill_yet, "TotalCharges"] = 0.0

    has_internet = (df["InternetService"] != "No").astype(int)

    # Nombre de services souscrits (corrige le bug du README d'origine)
    df["n_services"] = df[SERVICE_COLS].eq("Yes").sum(axis=1) + has_internet
    df["n_protection"] = df[PROTECTION_COLS].eq("Yes").sum(axis=1)

    # Écart entre le prix actuel et le prix moyen payé depuis l'arrivée :
    # > 0 = le client paie plus qu'avant (proxy d'une hausse de prix)
    avg_paid = (df["TotalCharges"] / df["tenure"].where(df["tenure"] > 0)).fillna(
        df["MonthlyCharges"]
    )
    df["charge_gap"] = df["MonthlyCharges"] - avg_paid

    df["auto_payment"] = (
        df["PaymentMethod"].str.contains("automatic", case=False).astype(int)
    )
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)

    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])


def build_preprocessor(exclude=()) -> ColumnTransformer:
    """Préprocesseur non ajusté : à fit sur le train uniquement.

    exclude : noms de features à retirer (sert aux tests d'ablation).
    """
    ex = set(exclude)
    num = [c for c in NUMERIC_FEATURES if c not in ex]
    binary = [c for c in BINARY_FEATURES if c not in ex]
    cat = [c for c in CATEGORICAL_FEATURES if c not in ex]

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    parts = []
    if num:
        parts.append(("num", numeric, num))
    if binary:
        parts.append(("bin", "passthrough", binary))
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                                           sparse_output=False), cat))
    prep = ColumnTransformer(parts, verbose_feature_names_out=False)
    return prep.set_output(transform="pandas")
