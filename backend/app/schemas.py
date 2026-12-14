from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(description="'ok' when the model is loaded, otherwise 'degraded'")
    model_loaded: bool
    version: str


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    class_names: list[str]
    image_size: int
    threshold: float
    test_metrics: dict[str, float | None] | None = None


class PredictionResponse(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1, description="Probability of the predicted label")
    probabilities: dict[str, float]
    latency_ms: float


class ErrorResponse(BaseModel):
    detail: str
