"""Dataset cleaning, deterministic splitting and tf.data pipelines.

The original notebook split a shuffled ``image_dataset_from_directory`` with
``take``/``skip``. That dataset reshuffles on every iteration, so the train,
validation and test batches overlapped and the reported test accuracy was
inflated. Here the split is done once, on file paths, with a fixed seed and
stratified by class, and it is saved so evaluation uses the same test files.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ml.config import ALLOWED_EXTENSIONS

logger = logging.getLogger(__name__)


@dataclass
class Split:
    class_names: list[str]
    train: list[tuple[str, int]]
    val: list[tuple[str, int]]
    test: list[tuple[str, int]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Split:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            class_names=raw["class_names"],
            train=[(p, int(y)) for p, y in raw["train"]],
            val=[(p, int(y)) for p, y in raw["val"]],
            test=[(p, int(y)) for p, y in raw["test"]],
        )


def discover_classes(data_dir: Path) -> list[str]:
    """Class names are the sub-directory names, sorted (same order as Keras)."""
    classes = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    if len(classes) != 2:
        raise ValueError(f"Expected exactly 2 class folders in {data_dir}, found {classes}")
    return classes


def is_valid_image(path: Path) -> bool:
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, SyntaxError):
        return False


def clean_dataset(data_dir: Path, delete: bool = False) -> list[Path]:
    """Find files that are not readable images of an allowed type.

    Returns the bad paths. Deletes them only when ``delete`` is True.
    """
    bad: list[Path] = []
    for class_name in discover_classes(data_dir):
        for path in sorted((data_dir / class_name).iterdir()):
            if path.is_file() and not is_valid_image(path):
                bad.append(path)
    for path in bad:
        logger.warning("Invalid image: %s", path)
        if delete:
            path.unlink()
    return bad


def list_samples(data_dir: Path) -> tuple[list[str], list[tuple[str, int]]]:
    classes = discover_classes(data_dir)
    samples = [
        (str(path), label)
        for label, name in enumerate(classes)
        for path in sorted((data_dir / name).iterdir())
        if path.is_file() and is_valid_image(path)
    ]
    return classes, samples


def stratified_split(
    samples: list[tuple[str, int]],
    class_names: list[str],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> Split:
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("Fractions must be between 0 and 1")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be < 1")

    rng = random.Random(seed)
    train, val, test = [], [], []
    for label in range(len(class_names)):
        group = [s for s in samples if s[1] == label]
        rng.shuffle(group)
        n_test = max(1, round(len(group) * test_fraction))
        n_val = max(1, round(len(group) * val_fraction))
        if n_test + n_val >= len(group):
            raise ValueError(f"Class '{class_names[label]}' has too few images ({len(group)})")
        test += group[:n_test]
        val += group[n_test : n_test + n_val]
        train += group[n_test + n_val :]
    for part in (train, val, test):
        rng.shuffle(part)
    return Split(class_names=class_names, train=train, val=val, test=test)


def make_dataset(
    samples: list[tuple[str, int]],
    image_size: int,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
):
    """Build a batched tf.data pipeline yielding (images in [0, 1], labels)."""
    import tensorflow as tf

    paths = [p for p, _ in samples]
    labels = [y for _, y in samples]

    def load(path, label):
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, (image_size, image_size))
        img.set_shape((image_size, image_size, 3))
        return img / 255.0, tf.cast(label, tf.float32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    return (
        ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
