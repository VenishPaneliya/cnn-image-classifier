"""End-to-end smoke test: train for one epoch on a tiny synthetic dataset."""

from __future__ import annotations

import json

import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow")

from ml.config import TrainConfig  # noqa: E402
from ml.model import build_model  # noqa: E402
from ml.train import train  # noqa: E402


def test_model_output_shape():
    model = build_model(image_size=64)
    assert model.output_shape == (None, 1)


@pytest.mark.slow
def test_train_writes_artifacts(tmp_path):
    data = tmp_path / "data"
    for name, color in (("happy", (250, 200, 0)), ("sad", (20, 40, 120))):
        (data / name).mkdir(parents=True)
        for i in range(12):
            Image.new("RGB", (48, 48), color).save(data / name / f"{i}.png")

    out = tmp_path / "models"
    results = train(
        TrainConfig(data_dir=data, output_dir=out, image_size=32, batch_size=8, epochs=1)
    )

    for name in (
        "imageclassifier.keras",
        "metadata.json",
        "split.json",
        "metrics.json",
        "history.json",
    ):
        assert (out / name).exists(), name
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["class_names"] == ["happy", "sad"]
    assert meta["image_size"] == 32
    assert 0.0 <= results["test"]["accuracy"] <= 1.0
