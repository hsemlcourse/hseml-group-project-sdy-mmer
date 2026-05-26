"""FastAPI app for local CP3 deployment."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import CLASS_LABELS
from src.prediction import (
    EXPECTED_FEATURES,
    MODEL_PATH,
    get_final_feature_set,
    predict_many,
    predict_one,
)

app = FastAPI(
    title="Otto Product Classification API",
    description="Local API for predicting Otto product categories.",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    """Request for one product prediction."""

    features: dict[str, Any] = Field(
        ...,
        description="Dictionary with feat_1 ... feat_93 numeric values.",
    )
    top_k: int = Field(default=3, ge=1, le=9)


class BatchPredictRequest(BaseModel):
    """Request for batch product prediction."""

    items: list[dict[str, Any]] = Field(
        ...,
        description="List of dictionaries with feat_1 ... feat_93 numeric values.",
    )
    top_k: int = Field(default=3, ge=1, le=9)


@app.get("/health")
def health() -> dict[str, object]:
    """Return service status and model availability."""

    model_available = MODEL_PATH.exists()
    return {
        "status": "ok" if model_available else "model_missing",
        "model_path": str(MODEL_PATH),
        "model_available": model_available,
        "feature_count": len(EXPECTED_FEATURES),
        "feature_set": get_final_feature_set(),
        "classes": list(CLASS_LABELS),
    }


@app.get("/features")
def features() -> dict[str, object]:
    """Return the request schema expected by /predict."""

    return {
        "features": list(EXPECTED_FEATURES),
        "classes": list(CLASS_LABELS),
        "example": {feature: 0 for feature in EXPECTED_FEATURES},
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, object]:
    """Predict one product category."""

    try:
        return predict_one(request.features, top_k=request.top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict_batch")
def predict_batch(request: BatchPredictRequest) -> dict[str, object]:
    """Predict categories for several products."""

    try:
        predictions = predict_many(request.items, top_k=request.top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"predictions": predictions}
