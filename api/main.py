from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.routers import health, predict
from src.predictor import ChurnPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = ChurnPredictor()   # chargé une fois, au démarrage
    yield


app = FastAPI(
    title="Churn Prediction API - Télécoms",
    description="Score de risque de départ d'un client et décision de campagne de rétention.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(health.router)
app.include_router(predict.router)
