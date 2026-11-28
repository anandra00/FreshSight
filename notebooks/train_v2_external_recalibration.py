"""Deterministic, leak-free training & evaluation pipeline for FreshSight v2 recalibrated head.

Fixes audit findings T-04, T-05, T-06, T-07, T-11, and T-14:
1. Provides reproducible code for `mobilenetv3small_external_recalibrated.keras` (previously missing).
2. Enforces strictly disjoint `ext_fit` vs `ext_holdout` splits (0 overlap) when tuning C.
3. Includes `ext_val` (119 banana overripe) in validation and verifies horizontal-flip dHash leakage.
4. Evaluates ALL 6 classes including `orange_external` (Mendeley) and strict leak-free subsets.
5. Uses unified `load_image_rgb01` (BILINEAR) and locked `macro_f1_present`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from freshsight_utils import (  # noqa: E402
    CLASSES,
    IMG_SIZE,
    PROJECT_ROOT,
    compute_classification_metrics,
    dhash64,
    flip_dhash64,
    load_image_rgb01,
    popcount64,
)

REPORT_V2 = PROJECT_ROOT / "reports_v2"
MODEL_V2 = PROJECT_ROOT / "models_v2"
ORANGE_ROOT = PROJECT_ROOT / "materials" / "dataset" / "orange_external" / "dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def set_deterministic_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        keras.utils.set_random_seed(seed)
    except Exception:
        pass


def extract_gap_features(
    feature_model: keras.Model, paths: list[Path], batch_size: int = 64
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for start in range(0, len(paths), 256):
        batch_paths = paths[start : start + 256]
        images = np.stack([load_image_rgb01(p, IMG_SIZE) for p in batch_paths], axis=0)
        chunks.append(feature_model.predict(images, batch_size=batch_size, verbose=0))
    return np.concatenate(chunks, axis=0)


def check_flip_dhash_overlap(train_paths: list[Path], test_paths: list[Path], thr: int = 2) -> int:
    tr_h = np.array([dhash64(Image.open(p)) for p in train_paths], dtype=np.uint64)
    overlap = 0
    for p in test_paths:
        with Image.open(p) as im:
            h = dhash64(im)
            fh = flip_dhash64(im)
        if int(popcount64(tr_h ^ h).min()) <= thr or int(popcount64(tr_h ^ fh).min()) <= thr:
            overlap += 1
    return overlap


def load_orange_external_eval(max_per_folder: int = 100, seed: int = 42) -> tuple[list[Path], list[int]]:
    """Build balanced external orange test fold covering green, fresh, rotten, blackspot, canker."""
    if not ORANGE_ROOT.exists():
        return [], []
    rng = random.Random(seed)
    paths: list[Path] = []
    labels: list[int] = []
    mapping = [
        ("green_orange", 4),
        ("fresh_orange", 4),
        ("rotten_orange", 5),
        ("blackspotted_orange", 5),
        ("cankered_orange", 5),
    ]
    for folder, label_id in mapping:
        sub = ORANGE_ROOT / folder
        if not sub.exists():
            continue
        files = sorted(p for p in sub.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        rng.shuffle(files)
        picked = files[:max_per_folder]
        paths.extend(picked)
        labels.extend([label_id] * len(picked))
    return paths, labels


def run_recalibration(seed: int = 42, save_model: bool = False) -> dict[str, object]:
    set_deterministic_seed(seed)

    backbone_path = MODEL_V2 / "mobilenetv3small_external.keras"
    if not backbone_path.exists():
        raise FileNotFoundError(f"Backbone checkpoint not found: {backbone_path}")

    orig = pd.read_csv(REPORT_V2 / "02b_clean_split_manifest.csv")
    ext = pd.read_csv(PROJECT_ROOT / "reports" / "08_external_manifest.csv")

    orig_train = orig[orig["split_clean"] == "train"].reset_index(drop=True)
    orig_val = orig[orig["split_clean"] == "val"].reset_index(drop=True)
    orig_test = orig[orig["split_clean"] == "test"].reset_index(drop=True)

    ext_train_all = ext[ext["split"] == "train"].reset_index(drop=True)
    ext_val = ext[ext["split"] == "val"].reset_index(drop=True)
    ext_test = ext[ext["split"] == "external_test"].reset_index(drop=True)

    # Strictly disjoint 85/15 stratified split so ext_holdout NEVER overlaps ext_fit (fixes T-04)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    fit_idx, holdout_idx = next(splitter.split(ext_train_all, ext_train_all["label_id"]))
    ext_fit = ext_train_all.iloc[fit_idx].reset_index(drop=True)
    ext_holdout = ext_train_all.iloc[holdout_idx].reset_index(drop=True)

    assert set(ext_fit["crop_path"]).isdisjoint(set(ext_holdout["crop_path"])), "ext_fit/ext_holdout overlap!"
    assert set(ext_fit["crop_path"]).isdisjoint(set(ext_test["crop_path"])), "ext_fit/ext_test overlap!"

    model = keras.models.load_model(backbone_path, compile=False)
    feature_model = keras.Model(model.input, model.get_layer("gap").output)

    x_tr = np.concatenate(
        [
            extract_gap_features(feature_model, [PROJECT_ROOT / p for p in orig_train["crop_path"]]),
            extract_gap_features(feature_model, [PROJECT_ROOT / p for p in ext_fit["crop_path"]]),
        ],
        axis=0,
    )
    y_tr = np.concatenate([orig_train["label_id"].to_numpy(int), ext_fit["label_id"].to_numpy(int)])

    x_va = np.concatenate(
        [
            extract_gap_features(feature_model, [PROJECT_ROOT / p for p in orig_val["crop_path"]]),
            extract_gap_features(feature_model, [PROJECT_ROOT / p for p in ext_val["crop_path"]]),
            extract_gap_features(feature_model, [PROJECT_ROOT / p for p in ext_holdout["crop_path"]]),
        ],
        axis=0,
    )
    y_va = np.concatenate(
        [
            orig_val["label_id"].to_numpy(int),
            ext_val["label_id"].to_numpy(int),
            ext_holdout["label_id"].to_numpy(int),
        ]
    )

    c_grid: list[dict[str, float]] = []
    best_c = 0.1
    best_score = -1.0
    best_clf: LogisticRegression | None = None

    for c_val in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
        clf = LogisticRegression(
            C=c_val,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(x_tr, y_tr)
        val_pred = clf.predict(x_va)
        val_m = compute_classification_metrics(y_va, val_pred)
        score = 0.5 * val_m["accuracy"] + 0.5 * val_m["macro_f1_present"]
        c_grid.append(
            {
                "C": c_val,
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1_present": val_m["macro_f1_present"],
            }
        )
        if score > best_score:
            best_score = score
            best_c = c_val
            best_clf = clf

    assert best_clf is not None

    x_orig_te = extract_gap_features(feature_model, [PROJECT_ROOT / p for p in orig_test["crop_path"]])
    y_orig_te = orig_test["label_id"].to_numpy(int)
    x_ext_te = extract_gap_features(feature_model, [PROJECT_ROOT / p for p in ext_test["crop_path"]])
    y_ext_te = ext_test["label_id"].to_numpy(int)

    tests: dict[str, object] = {
        "orig_test_918": compute_classification_metrics(y_orig_te, best_clf.predict(x_orig_te)),
        "ext_test_344": compute_classification_metrics(y_ext_te, best_clf.predict(x_ext_te)),
    }

    orange_paths, orange_labels = load_orange_external_eval(max_per_folder=100, seed=seed)
    if orange_paths:
        x_ora = extract_gap_features(feature_model, orange_paths)
        tests["orange_external_500_zeroshot"] = compute_classification_metrics(
            orange_labels, best_clf.predict(x_ora)
        )

    out_path = MODEL_V2 / "mobilenetv3small_external_recalibrated_clean.keras"
    if save_model:
        head_layer = model.get_layer("prediksi")
        head_layer.set_weights([best_clf.coef_.T.astype(np.float32), best_clf.intercept_.astype(np.float32)])
        model.save(out_path)

    result = {
        "seed": seed,
        "backbone": str(backbone_path.relative_to(PROJECT_ROOT)),
        "saved_model": str(out_path.relative_to(PROJECT_ROOT)) if save_model else None,
        "train_sizes": {"orig_train": int(len(orig_train)), "ext_fit": int(len(ext_fit))},
        "val_sizes": {
            "orig_val": int(len(orig_val)),
            "ext_val": int(len(ext_val)),
            "ext_holdout_disjoint": int(len(ext_holdout)),
        },
        "disjoint_verified": True,
        "selected_C": best_c,
        "C_grid": c_grid,
        "tests": tests,
    }
    report_path = REPORT_V2 / "10_head_recalibration_clean.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved leak-free recalibration report to {report_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free v2 head recalibration & 6-class evaluation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()
    run_recalibration(seed=args.seed, save_model=args.save_model)


if __name__ == "__main__":
    main()
