from fastapi import APIRouter, Request

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request):
    predictor = request.app.state.predictor
    return {
        "status": "ok",
        "model": predictor.card["model"],
        "threshold": predictor.threshold,
        "input_columns": len(predictor.input_columns),
        "versions": predictor.card.get("versions", {}),
    }
