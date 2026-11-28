"""Shared, deterministic ML utilities for FreshSight training, deduplication, and evaluation.

Eliminates copy-pasted hashing/preprocessing across notebooks and scripts, enforces
path portability (no hardcoded user paths), and locks macro-F1 to present classes.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

PROJECT_ROOT = Path(os.environ.get("FRESHSIGHT_ROOT", Path(__file__).resolve().parents[1]))
IMG_SIZE = 224
CLASSES = [
    "fresh_apple",
    "rotten_apple",
    "fresh_banana",
    "rotten_banana",
    "fresh_orange",
    "rotten_orange",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x: np.ndarray | np.uint64 | int) -> np.ndarray | int:
    """Fast Hamming popcount for uint64 scalars or arrays."""
    if isinstance(x, (int, np.integer)):
        return int(bin(int(x) & 0xFFFFFFFFFFFFFFFF).count("1"))
    arr = np.asarray(x, dtype=np.uint64)
    return _POPCOUNT_LUT[arr.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def dhash64(image: Image.Image) -> np.uint64:
    """64-bit difference hash (9x8 grayscale bilinear)."""
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    value = np.uint64(0)
    for bit in bits:
        value = (value << np.uint64(1)) | np.uint64(int(bit))
    return value


def flip_dhash64(image: Image.Image) -> np.uint64:
    """Horizontal-mirror 64-bit dHash to catch mirrored near-duplicate leakage across splits."""
    return dhash64(ImageOps.mirror(image))


def load_image_rgb01(path: Path | str, img_size: int = IMG_SIZE) -> np.ndarray:
    """Canonical RGB float32 [0, 1] bilinear loader aligned with MobileNetV3 Rescaling(2, -1)."""
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        image = image.resize((img_size, img_size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0


def compute_classification_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    classes: list[str] = CLASSES,
) -> dict[str, object]:
    """Compute accuracy, present-class macro-F1 (locked denominator), and full 6-class metrics."""
    yt = np.asarray(list(y_true), dtype=int)
    yp = np.asarray(list(y_pred), dtype=int)
    present_labels = sorted(np.unique(yt).tolist())
    all_labels = list(range(len(classes)))

    report = classification_report(
        yt,
        yp,
        labels=all_labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    return {
        "n": int(len(yt)),
        "present_classes": [classes[i] for i in present_labels],
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1_present": float(
            f1_score(yt, yp, labels=present_labels, average="macro", zero_division=0)
        ),
        "macro_f1_all6": float(
            f1_score(yt, yp, labels=all_labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(yt, yp, labels=present_labels, average="weighted", zero_division=0)
        ),
        "per_class": {c: {k: float(v) for k, v in report[c].items()} for c in classes},
        "confusion_matrix": confusion_matrix(yt, yp, labels=all_labels).tolist(),
    }
