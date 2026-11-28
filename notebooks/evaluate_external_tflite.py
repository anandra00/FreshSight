import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from freshsight_utils import IMG_SIZE, PROJECT_ROOT as ROOT, compute_classification_metrics, load_image_rgb01


def evaluate(model_path, df):
    interp = tf.lite.Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    preds = []
    for p in df.crop_path:
        x = load_image_rgb01(ROOT / p, IMG_SIZE)[None].astype(np.float32)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        preds.append(int(interp.get_tensor(out["index"])[0].argmax()))
    y = df.label_id.to_numpy(dtype=int)
    m = compute_classification_metrics(y, preds)
    return {
        "accuracy": m["accuracy"],
        "macro_f1_present": m["macro_f1_present"],
        "macro_f1_all6": m["macro_f1_all6"],
    }


orig = pd.read_csv(ROOT / "reports" / "02_crops_manifest.csv")
test = orig[orig.split == "test"].copy()
ext = pd.read_csv(ROOT / "reports" / "08_external_manifest.csv")
ext_test = ext[ext.split == "external_test"].copy()

results = {}
for name in ["mobilenetv3_external_float32.tflite", "mobilenetv3_external_dynamic.tflite"]:
    p = ROOT / "models" / name
    results[name] = {"original_test": evaluate(p, test), "external_test": evaluate(p, ext_test)}
    print(name, results[name])
(ROOT / "reports" / "08_external_tflite_metrics.json").write_text(
    json.dumps(results, indent=2), encoding="utf-8")
