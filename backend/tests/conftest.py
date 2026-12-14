from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.services.classifier import ImageClassifier, ModelMetadata


class FakeModel:
    """Stands in for the Keras model: returns a fixed probability of 'sad'."""

    def __init__(self, p_sad: float = 0.8):
        self.p_sad = p_sad
        self.last_batch: np.ndarray | None = None

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.last_batch = batch
        return np.array([[self.p_sad]], dtype=np.float32)


def nearest_resize(array: np.ndarray, size: int) -> np.ndarray:
    """TensorFlow-free resize so the API tests run without TF installed."""
    img = Image.fromarray(array.astype(np.uint8)).resize((size, size))
    return np.asarray(img, dtype=np.float32)


METADATA = ModelMetadata(version="test", class_names=["happy", "sad"], image_size=32, threshold=0.5)


def make_classifier(model=None) -> ImageClassifier:
    return ImageClassifier(METADATA, model=model, resize=nearest_resize)


def image_bytes(fmt: str = "PNG", size=(64, 48), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color=128 if mode == "L" else (200, 100, 50)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def settings() -> Settings:
    return Settings(max_upload_mb=1)


@pytest.fixture
def fake_model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def client(settings, fake_model):
    app = create_app(settings, classifier=make_classifier(fake_model))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client_no_model(settings):
    app = create_app(settings, classifier=make_classifier(None))
    with TestClient(app) as c:
        yield c
