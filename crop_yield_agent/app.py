from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field

from agent import YieldAgent


BASE_DIR = Path(__file__).resolve().parent


class YieldPredictionRequest(BaseModel):
    """Generic request schema that matches the Kaggle yield dataset columns after training."""

    Crop: str | None = Field(default=None, description="Crop name")
    Country: str | None = Field(default=None, description="Country")
    Year: int | None = Field(default=None, description="Year")
    Area: float | None = Field(default=None, description="Area")
    Fertilizer: float | None = Field(default=None, description="Fertilizer usage")
    Pesticide: float | None = Field(default=None, description="Pesticide usage")
    Average_Temperature: float | None = Field(default=None, description="Average temperature")
    Average_Rainfall: float | None = Field(default=None, description="Average rainfall")
    item: str | None = None
    crop: str | None = None
    area: float | None = None
    rainfall: float | None = None

    class Config:
        extra = "allow"


class YieldPredictionResponse(BaseModel):
    predicted_yield: float
    confidence: float
    model_used: str
    report: str


class HistoryRecord(BaseModel):
    id: int
    timestamp: str
    features_json: str
    predicted_yield: float
    confidence: float
    report: str


class ModelMetricRecord(BaseModel):
    model_name: str
    mae: float
    rmse: float
    r2: float
    is_best: int
    created_at: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = YieldAgent()
    yield


app = FastAPI(
    title="Crop Yield Prediction Agent",
    version="1.0.0",
    description="Train, compare, and serve crop yield regression models with reporting support.",
    lifespan=lifespan,
)


def get_agent(request: Request) -> YieldAgent:
    agent = getattr(request.app.state, "agent", None)
    if agent is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Service is still starting")
    return agent


@app.post("/predict-yield", response_model=YieldPredictionResponse)
def predict_yield(payload: YieldPredictionRequest, agent: YieldAgent = Depends(get_agent)):
    try:
        return agent.predict(payload.model_dump(exclude_none=True))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Yield prediction failed") from exc


@app.get("/history", response_model=list[HistoryRecord])
def history(agent: YieldAgent = Depends(get_agent)):
    return agent.history()


@app.get("/model-metrics", response_model=list[ModelMetricRecord])
def model_metrics(agent: YieldAgent = Depends(get_agent)):
    return agent.model_metrics()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "running"}
