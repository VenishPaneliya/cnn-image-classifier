from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from ml.data import Split, clean_dataset, list_samples, stratified_split
from ml.metrics import binary_metrics, roc_auc


@pytest.fixture
def dataset(tmp_path):
    for name, color in (("happy", (250, 200, 0)), ("sad", (20, 40, 120))):
        d = tmp_path / name
        d.mkdir()
        for i in range(20):
            Image.new("RGB", (40, 30), color).save(d / f"{i}.jpg")
    (tmp_path / "sad" / "broken.jpg").write_bytes(b"not an image")
    (tmp_path / "happy" / "notes.txt").write_text("text")
    return tmp_path


def test_clean_reports_without_deleting(dataset):
    bad = clean_dataset(dataset, delete=False)
    assert {p.name for p in bad} == {"broken.jpg", "notes.txt"}
    assert (dataset / "sad" / "broken.jpg").exists()


def test_clean_deletes(dataset):
    clean_dataset(dataset, delete=True)
    assert not (dataset / "sad" / "broken.jpg").exists()


def test_list_samples_skips_invalid(dataset):
    classes, samples = list_samples(dataset)
    assert classes == ["happy", "sad"]
    assert len(samples) == 40


def test_split_is_disjoint_stratified_and_deterministic(dataset, tmp_path):
    classes, samples = list_samples(dataset)
    a = stratified_split(samples, classes, 0.2, 0.1, seed=7)
    b = stratified_split(samples, classes, 0.2, 0.1, seed=7)
    assert a == b

    train, val, test = ({p for p, _ in part} for part in (a.train, a.val, a.test))
    assert not (train & val or train & test or val & test)
    assert len(train | val | test) == 40
    for part in (a.val, a.test):
        assert {y for _, y in part} == {0, 1}

    path = tmp_path / "split.json"
    a.save(path)
    assert Split.load(path) == a


def test_split_rejects_bad_fractions(dataset):
    classes, samples = list_samples(dataset)
    with pytest.raises(ValueError):
        stratified_split(samples, classes, 0.6, 0.5, seed=0)


def test_binary_metrics():
    m = binary_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.4, 0.6, 0.1]))
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["accuracy"] == 0.5
    assert m["f1"] == 0.5


def test_roc_auc():
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert roc_auc(np.array([1, 1]), np.array([0.1, 0.2])) is None
