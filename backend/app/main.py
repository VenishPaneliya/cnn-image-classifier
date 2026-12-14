from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.routes import router
from app.config import Settings, get_settings
from app.logging_config import configure_logging
from app.services.classifier import ImageClassifier, load_metadata

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None, classifier: ImageClassifier | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if classifier is not None:
            app.state.classifier = classifier
        else:
            try:
                app.state.classifier = ImageClassifier.from_settings(settings)
            except Exception:
                # Keep the API up (health reports 'degraded') rather than crash-looping.
                logger.exception("Failed to load model")
                app.state.classifier = ImageClassifier(load_metadata(settings))
        yield

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Classifies a photo of a face as happy or sad with a CNN.",
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.include_router(router)
    return app


app = create_app()
