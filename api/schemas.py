"""Schémas Pydantic : validation stricte des entrées et forme de la réponse."""
from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]

INTERNET_DEPENDENT = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

EXAMPLE = {
    "tenure": 3, "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}


class CustomerFeatures(BaseModel):
    """Les 16 variables du modèle final."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE})

    tenure: int = Field(ge=0, le=120, description="Ancienneté en mois")
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ]

    @model_validator(mode="after")
    def check_consistency(self):
        """Refuse les combinaisons impossibles dans les données d'entraînement."""
        if self.InternetService == "No":
            for name in INTERNET_DEPENDENT:
                if getattr(self, name) != "No internet service":
                    raise ValueError(
                        f"{name} doit valoir 'No internet service' quand InternetService vaut 'No'"
                    )
        else:
            for name in INTERNET_DEPENDENT:
                if getattr(self, name) == "No internet service":
                    raise ValueError(
                        f"{name} ne peut pas valoir 'No internet service' quand le client a internet"
                    )
        if self.PhoneService == "No" and self.MultipleLines != "No phone service":
            raise ValueError("MultipleLines doit valoir 'No phone service' quand PhoneService vaut 'No'")
        if self.PhoneService == "Yes" and self.MultipleLines == "No phone service":
            raise ValueError("MultipleLines ne peut pas valoir 'No phone service' quand le client a le téléphone")
        return self


class Driver(BaseModel):
    feature: str
    value: Union[str, int, float]
    contribution: float = Field(description="Contribution au score, en log-odds")
    effect: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    threshold: float
    contact_recommended: bool
    top_drivers: list[Driver]
