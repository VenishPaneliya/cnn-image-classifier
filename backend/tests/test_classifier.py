from __future__ import annotations

import json

import pytest

from app.config import Settings
from app.services.classifier import (
    ImageClassifier,
    ModelMetadata,
    ModelNotLoadedError,
    load_metadata,
)
from tests.conftest import FakeModel, image_bytes, make_classifier


def test_threshold_boundary_is_negative_class():
    # Matches the notebook: label is 'sad' only when p > 0.5.
    result = make_classifier(FakeModel(0.5)).predict(image_bytes())
    assert result.label == "happy"


def test_probabilities_sum_to_one():
    result = make_classifier(FakeModel(0.37)).predict(image_bytes())
    assert sum(result.probabilities.values()) == pytest.approx(1.0)


def test_predict_without_model_raises():
    with pytest.raises(ModelNotLoadedError):
        make_classifier(None).predict(image_bytes())


def test_requires_two_classes():
    with pytest.raises(ValueError):
        ImageClassifier(ModelMetadata("v", ["a", "b", "c"], 32, 0.5))


def test_metadata_defaults_when_file_missing(tmp_path):
    s = Settings(metadata_path=tmp_path / "missing.json")
    m = load_metadata(s)
    assert m.class_names == ["happy", "sad"]
    assert m.image_size == 256
    assert m.version == "unversioned"


def test_metadata_read_from_file(tmp_path):
    path = tmp_path / "metadata.json"
    path.write_text(
        json.dumps({"version": "v2", "class_names": ["calm", "angry"], "image_size": 128})
    )
    m = load_metadata(Settings(metadata_path=path))
    assert (m.version, m.class_names, m.image_size, m.threshold) == (
        "v2",
        ["calm", "angry"],
        128,
        0.5,
    )


def test_from_settings_without_model_file(tmp_path):
    s = Settings(model_path=tmp_path / "none.keras", metadata_path=tmp_path / "none.json")
    assert ImageClassifier.from_settings(s).is_loaded is False
