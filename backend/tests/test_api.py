from __future__ import annotations

import pytest

from tests.conftest import image_bytes


def upload(client, data: bytes, content_type: str = "image/png", name: str = "face.png"):
    return client.post("/api/v1/predict", files={"file": (name, data, content_type)})


def test_health_ok(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_loaded"] is True


def test_health_degraded_without_model(client_no_model):
    r = client_no_model.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "degraded", "model_loaded": False, "version": "1.0.0"}


def test_model_info(client):
    r = client.get("/api/v1/model")
    assert r.status_code == 200
    assert r.json()["class_names"] == ["happy", "sad"]
    assert r.json()["model_version"] == "test"


def test_predict_sad(client):
    r = upload(client, image_bytes())
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "sad"
    assert body["confidence"] == pytest.approx(0.8)
    assert body["probabilities"]["happy"] == pytest.approx(0.2)
    assert body["latency_ms"] >= 0


def test_predict_happy(client, fake_model):
    fake_model.p_sad = 0.1
    r = upload(client, image_bytes("JPEG"), "image/jpeg", "face.jpg")
    assert r.status_code == 200
    assert r.json()["label"] == "happy"
    assert r.json()["confidence"] == pytest.approx(0.9)


def test_preprocessing_shape_and_range(client, fake_model):
    upload(client, image_bytes(mode="L"))  # grayscale input is converted to RGB
    batch = fake_model.last_batch
    assert batch.shape == (1, 32, 32, 3)
    assert batch.min() >= 0.0 and batch.max() <= 1.0


def test_rejects_unsupported_type(client):
    r = upload(client, b"hello", "text/plain", "notes.txt")
    assert r.status_code == 415


def test_rejects_corrupt_image(client):
    r = upload(client, b"not really a png", "image/png")
    assert r.status_code == 400
    assert "readable image" in r.json()["detail"]


def test_rejects_empty_file(client):
    assert upload(client, b"").status_code == 400


def test_rejects_too_large(client):
    r = upload(client, b"0" * (1024 * 1024 + 10))
    assert r.status_code == 413


def test_predict_503_without_model(client_no_model):
    r = upload(client_no_model, image_bytes())
    assert r.status_code == 503
