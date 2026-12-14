"""Model loading, preprocessing and inference.

Preprocessing mirrors training exactly: decode to RGB, resize to a square
with tf.image.resize (bilinear), scale to [0, 1]. Note the original notebook
tested with cv2.imread, which returns BGR; that mismatch is avoided here.
"""

from __future__ import annotations

import io
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import Settings

logger = logging.getLogger(__name__)

# Guard against decompression bombs (a tiny file that expands to a huge image).
Image.MAX_IMAGE_PIXELS = 40_000_000


class InvalidImageError(ValueError):
    pass


class ModelNotLoadedError(RuntimeError):
    pass


class Predictor(Protocol):
    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray: ...


@dataclass(frozen=True)
class ModelMetadata:
    version: str
    class_names: list[str]
    image_size: int
    threshold: float
    test_metrics: dict | None = None


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float


def load_metadata(settings: Settings) -> ModelMetadata:
    defaults = ModelMetadata(
        version="unversioned",
        class_names=settings.default_class_names,
        image_size=settings.default_image_size,
        threshold=settings.default_threshold,
    )
    path: Path = settings.metadata_path
    if not path.exists():
        logger.info("No metadata at %s; using defaults", path)
        return defaults
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ModelMetadata(
        version=str(raw.get("version", defaults.version)),
        class_names=list(raw.get("class_names", defaults.class_names)),
        image_size=int(raw.get("image_size", defaults.image_size)),
        threshold=float(raw.get("threshold", defaults.threshold)),
        test_metrics=raw.get("test_metrics"),
    )


def _resize(array: np.ndarray, size: int) -> np.ndarray:
    import tensorflow as tf

    return tf.image.resize(array, (size, size)).numpy()


class ImageClassifier:
    def __init__(self, metadata: ModelMetadata, model: Predictor | None = None, resize=_resize):
        if len(metadata.class_names) != 2:
            raise ValueError("Binary classifier needs exactly two class names")
        self.metadata = metadata
        self._model = model
        self._resize = resize
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> ImageClassifier:
        metadata = load_metadata(settings)
        instance = cls(metadata)
        if settings.model_path.exists():
            instance.load(settings.model_path)
        else:
            logger.warning(
                "Model file not found at %s; /predict will return 503", settings.model_path
            )
        return instance

    def load(self, path: Path) -> None:
        import tensorflow as tf

        logger.info("Loading model from %s", path)
        self._model = tf.keras.models.load_model(path, compile=False)
        # Warm up so the first real request is not slow.
        size = self.metadata.image_size
        self._model.predict(np.zeros((1, size, size, 3), dtype=np.float32), verbose=0)
        logger.info("Model loaded (version %s)", self.metadata.version)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def preprocess(self, data: bytes) -> np.ndarray:
        try:
            with Image.open(io.BytesIO(data)) as img:
                img = ImageOps.exif_transpose(img)
                rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise InvalidImageError("File is not a readable image") from exc
        resized = self._resize(rgb, self.metadata.image_size)
        return np.expand_dims(resized / 255.0, 0).astype(np.float32)

    def predict(self, data: bytes) -> Prediction:
        if self._model is None:
            raise ModelNotLoadedError("Model is not loaded")
        start = time.perf_counter()
        batch = self.preprocess(data)
        with self._lock:
            p_positive = float(np.asarray(self._model.predict(batch, verbose=0)).ravel()[0])
        p_positive = min(max(p_positive, 0.0), 1.0)

        negative, positive = self.metadata.class_names
        is_positive = p_positive > self.metadata.threshold
        return Prediction(
            label=positive if is_positive else negative,
            confidence=p_positive if is_positive else 1 - p_positive,
            probabilities={negative: 1 - p_positive, positive: p_positive},
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )
