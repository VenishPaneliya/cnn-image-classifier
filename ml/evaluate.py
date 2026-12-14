"""Evaluate a trained model on the held-out test split.

Usage:
    python -m ml.evaluate --model-dir models
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from ml.config import (
    IMAGE_SIZE,
    METRICS_FILENAME,
    MODEL_FILENAME,
    SPLIT_FILENAME,
)
from ml.data import Split, make_dataset
from ml.metrics import binary_metrics

logger = logging.getLogger(__name__)


def predict_split(model, samples, image_size: int, batch_size: int = 32):
    ds = make_dataset(samples, image_size, batch_size, shuffle=False)
    y_prob = model.predict(ds, verbose=0).ravel()
    y_true = np.array([y for _, y in samples])
    return y_true, y_prob


def evaluate(
    model_dir: Path, image_size: int = IMAGE_SIZE, threshold: float = 0.5, model=None
) -> dict:
    import tensorflow as tf

    split = Split.load(model_dir / SPLIT_FILENAME)
    if model is None:
        model = tf.keras.models.load_model(model_dir / MODEL_FILENAME, compile=False)

    results = {"class_names": split.class_names, "positive_class": split.class_names[1]}
    for name in ("val", "test"):
        y_true, y_prob = predict_split(model, getattr(split, name), image_size)
        results[name] = binary_metrics(y_true, y_prob, threshold)

    # Majority-class baseline: what accuracy you get by always predicting the
    # most common training label. The model has to beat this to be useful.
    train_labels = [y for _, y in split.train]
    majority = int(np.bincount(train_labels).argmax())
    test_labels = np.array([y for _, y in split.test])
    results["baseline_majority_test_accuracy"] = float((test_labels == majority).mean())

    (model_dir / METRICS_FILENAME).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    results = evaluate(args.model_dir, args.image_size, args.threshold)
    t = results["test"]
    print(
        f"Test n={t['n']}  acc={t['accuracy']:.3f}  precision={t['precision']:.3f}  "
        f"recall={t['recall']:.3f}  f1={t['f1']:.3f}  auc={t['roc_auc']}"
    )
    print(f"Majority-class baseline acc={results['baseline_majority_test_accuracy']:.3f}")


if __name__ == "__main__":
    main()
