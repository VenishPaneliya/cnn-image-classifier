from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings, read from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())

    app_name: str = "Mood Image Classifier API"
    environment: str = "development"
    log_level: str = "INFO"

    # The trained model. The notebook's original imageclassifier.h5 also works.
    model_path: Path = Path("models/imageclassifier.keras")
    # Optional; if missing, the notebook defaults below are used.
    metadata_path: Path = Path("models/metadata.json")

    default_class_names: list[str] = ["happy", "sad"]
    default_image_size: int = 256
    default_threshold: float = 0.5

    max_upload_mb: float = Field(default=5.0, gt=0)
    allowed_content_types: list[str] = ["image/jpeg", "image/png", "image/bmp", "image/webp"]
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8080"]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
