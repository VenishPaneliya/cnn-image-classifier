"""Shared constants and training configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

IMAGE_SIZE = 256
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
MODEL_FILENAME = "imageclassifier.keras"
METADATA_FILENAME = "metadata.json"
SPLIT_FILENAME = "split.json"
METRICS_FILENAME = "metrics.json"
HISTORY_FILENAME = "history.json"


@dataclass
class TrainConfig:
    data_dir: Path = Path("data/raw")
    output_dir: Path = Path("models")
    image_size: int = IMAGE_SIZE
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 1e-3
    val_fraction: float = 0.2
    test_fraction: float = 0.1
    seed: int = 42
    early_stopping_patience: int = 8
    clean: bool = True
