"""Train the happy/sad CNN.

Usage:
    python -m ml.train --data-dir data/raw --output-dir models

Writes to the output directory:
    imageclassifier.keras  trained model (best val_loss)
    split.json             exact train/val/test file lists
    history.json           per-epoch training curves
    metrics.json           val/test metrics and a majority-class baseline
    metadata.json          what the API needs to serve the model
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from ml.config import (
    HISTORY_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    SPLIT_FILENAME,
    TrainConfig,
)
from ml.data import clean_dataset, list_samples, make_dataset, stratified_split
from ml.evaluate import evaluate
from ml.model import build_model

logger = logging.getLogger(__name__)


def train(cfg: TrainConfig) -> dict:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(cfg.seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    if cfg.clean:
        bad = clean_dataset(cfg.data_dir, delete=False)
        if bad:
            logger.warning("Skipping %d unreadable/unsupported files", len(bad))

    class_names, samples = list_samples(cfg.data_dir)
    split = stratified_split(samples, class_names, cfg.val_fraction, cfg.test_fraction, cfg.seed)
    logger.info(
        "Classes %s | train=%d val=%d test=%d",
        class_names,
        len(split.train),
        len(split.val),
        len(split.test),
    )

    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    split.save(out / SPLIT_FILENAME)

    train_ds = make_dataset(split.train, cfg.image_size, cfg.batch_size, True, cfg.seed)
    val_ds = make_dataset(split.val, cfg.image_size, cfg.batch_size, False)

    model = build_model(cfg.image_size, cfg.learning_rate)
    model_path = out / MODEL_FILENAME
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg.early_stopping_patience, restore_best_weights=True
        ),
    ]
    if importlib.util.find_spec("tensorboard") is not None:
        callbacks.append(tf.keras.callbacks.TensorBoard(log_dir=str(out / "logs")))
    else:
        logger.info("tensorboard not installed; skipping TensorBoard logs")
    history = model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs, callbacks=callbacks)
    (out / HISTORY_FILENAME).write_text(
        json.dumps({k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=2),
        encoding="utf-8",
    )

    results = evaluate(out, cfg.image_size, model=model)

    metadata = {
        "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "class_names": class_names,
        "image_size": cfg.image_size,
        "threshold": 0.5,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "epochs_run": len(history.history["loss"]),
        "dataset_sizes": {
            "train": len(split.train),
            "val": len(split.val),
            "test": len(split.test),
        },
        "test_metrics": {
            k: results["test"][k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")
        },
    }
    (out / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved model to %s", model_path)
    return results


def parse_args() -> TrainConfig:
    d = TrainConfig()
    p = argparse.ArgumentParser(description="Train the happy/sad CNN")
    p.add_argument("--data-dir", type=Path, default=d.data_dir)
    p.add_argument("--output-dir", type=Path, default=d.output_dir)
    p.add_argument("--image-size", type=int, default=d.image_size)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--learning-rate", type=float, default=d.learning_rate)
    p.add_argument("--val-fraction", type=float, default=d.val_fraction)
    p.add_argument("--test-fraction", type=float, default=d.test_fraction)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--patience", type=int, default=d.early_stopping_patience)
    p.add_argument("--no-clean", action="store_true", help="Skip the image validity scan")
    a = p.parse_args()
    return TrainConfig(
        data_dir=a.data_dir,
        output_dir=a.output_dir,
        image_size=a.image_size,
        batch_size=a.batch_size,
        epochs=a.epochs,
        learning_rate=a.learning_rate,
        val_fraction=a.val_fraction,
        test_fraction=a.test_fraction,
        seed=a.seed,
        early_stopping_patience=a.patience,
        clean=not a.no_clean,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = train(parse_args())
    t = results["test"]
    print(f"Test accuracy={t['accuracy']:.3f} f1={t['f1']:.3f} auc={t['roc_auc']}")
    print(f"Majority-class baseline={results['baseline_majority_test_accuracy']:.3f}")


if __name__ == "__main__":
    main()
