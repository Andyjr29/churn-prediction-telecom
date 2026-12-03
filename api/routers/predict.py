from fastapi import APIRouter, Request

from api.schemas import CustomerFeatures, PredictionResponse

router = APIRouter(tags=["prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures, request: Request):
    """Probabilité de départ, décision au seuil de rentabilité et 3 raisons principales."""
    return request.app.state.predictor.predict(customer.model_dump())
