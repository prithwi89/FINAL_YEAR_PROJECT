"""Evaluate the fine-tuned model on the TEST set and save results/mobilenet_ft_multilabel.json.
   python save_ft_results.py [--threshold 0.25]"""
import argparse, json, os, time
import numpy as np
import tensorflow as tf
from sklearn.metrics import (classification_report, f1_score, hamming_loss,
                             accuracy_score)
from config import CLASSES, THRESHOLD, IMG_SIZE, MODELS_DIR, RESULTS_DIR
from data_multilabel import make_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--threshold", type=float, default=THRESHOLD)
t = ap.parse_args().threshold

path = os.path.join(MODELS_DIR, "mobilenet_ft_multilabel.keras")
model = tf.keras.models.load_model(path, compile=False)
test_ds, y_test = make_dataset("test")
yt = y_test.astype(int)
probs = model.predict(test_ds, verbose=0)
yp = (probs >= t).astype(int)

# ---- speed: average of 50 single-image forward passes ----
x = np.random.rand(1, *IMG_SIZE, 3).astype("float32")
for _ in range(5):
    model(x, training=False)
t0 = time.perf_counter()
for _ in range(50):
    model(x, training=False)
ms = (time.perf_counter() - t0) / 50 * 1000

res = {"model": "mobilenet_ft", "mode": "multilabel", "threshold": t,
       "hamming_loss": float(hamming_loss(yt, yp)),
       "subset_accuracy": float(accuracy_score(yt, yp)),
       "micro_f1": float(f1_score(yt, yp, average="micro", zero_division=0)),
       "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
       "params": int(model.count_params()),
       "size_mb": round(os.path.getsize(path) / 1e6, 2),
       "ms_per_image": round(ms, 2),
       "per_class": classification_report(yt, yp, target_names=CLASSES,
                                          output_dict=True, zero_division=0)}
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(os.path.join(RESULTS_DIR, "mobilenet_ft_multilabel.json"), "w") as f:
    json.dump(res, f, indent=2)

print(classification_report(yt, yp, target_names=CLASSES, zero_division=0))
print(f"Threshold        : {t}")
print(f"Macro-F1         : {res['macro_f1']:.3f}")
print(f"Hamming loss     : {res['hamming_loss']:.3f}  (per-label accuracy {1 - res['hamming_loss']:.1%})")
print(f"Exact-match acc. : {res['subset_accuracy']:.1%}  ({int(round(res['subset_accuracy'] * len(yt)))} of {len(yt)} images)")
print(f"Size / speed     : {res['size_mb']} MB, {res['ms_per_image']} ms per image")