from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app import __version__
from app.config import Settings
from app.schemas import ErrorResponse, HealthResponse, ModelInfo, PredictionResponse
from app.services.classifier import ImageClassifier, InvalidImageError, ModelNotLoadedError

router = APIRouter(prefix="/api/v1")


def get_classifier(request: Request) -> ImageClassifier:
    return request.app.state.classifier


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(classifier: ImageClassifier = Depends(get_classifier)) -> HealthResponse:
    return HealthResponse(
        status="ok" if classifier.is_loaded else "degraded",
        model_loaded=classifier.is_loaded,
        version=__version__,
    )


@router.get("/model", response_model=ModelInfo, tags=["model"])
def model_info(classifier: ImageClassifier = Depends(get_classifier)) -> ModelInfo:
    m = classifier.metadata
    return ModelInfo(
        model_version=m.version,
        class_names=m.class_names,
        image_size=m.image_size,
        threshold=m.threshold,
        test_metrics=m.test_metrics,
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["model"],
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def predict(
    file: UploadFile = File(..., description="A JPEG, PNG, BMP or WebP image"),
    classifier: ImageClassifier = Depends(get_classifier),
    settings: Settings = Depends(get_app_settings),
) -> PredictionResponse:
    if file.content_type not in settings.allowed_content_types:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type '{file.content_type}'. "
            f"Allowed: {', '.join(settings.allowed_content_types)}",
        )

    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            413,  # Content Too Large
            f"File exceeds {settings.max_upload_mb:g} MB",
        )
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty file")

    try:
        result = await run_in_threadpool(classifier.predict, data)
    except ModelNotLoadedError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    except InvalidImageError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    return PredictionResponse(
        label=result.label,
        confidence=result.confidence,
        probabilities=result.probabilities,
        latency_ms=result.latency_ms,
    )
