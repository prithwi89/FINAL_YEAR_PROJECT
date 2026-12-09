"""Run this to get the full accuracy report + graphs of your best model.
python check_accuracy.py"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, f1_score,
                             hamming_loss, accuracy_score)
import tensorflow as tf
from config import CLASSES, THRESHOLD, MODELS_DIR
from data_multilabel import make_dataset

MODEL_PATH = os.path.join(MODELS_DIR, "mobilenet_ft_multilabel.keras")

# ── Load model and data ──────────────────────────────────────────────────────
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("Loading test data...")
test_ds, y_test = make_dataset("test")
y_test = y_test.astype(int)

print("Running predictions...")
probs = model.predict(test_ds, verbose=1)
y_pred = (probs >= THRESHOLD).astype(int)

# ── Print text report ────────────────────────────────────────────────────────
print("\n" + "="*60)
print("FULL ACCURACY REPORT — Fine-tuned MobileNetV2")
print("="*60)

print("\n📊 PER-CLASS RESULTS:")
print(classification_report(y_test, y_pred, target_names=CLASSES, zero_division=0))

print("📈 OVERALL METRICS:")
print(f"  Macro-F1 Score   : {f1_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
print(f"  Micro-F1 Score   : {f1_score(y_test, y_pred, average='micro', zero_division=0):.4f}")
print(f"  Hamming Loss     : {hamming_loss(y_test, y_pred):.4f}")
print(f"  Subset Accuracy  : {accuracy_score(y_test, y_pred)*100:.2f}%")
print("="*60)

print("\n📋 PER-CLASS CONFIDENCE (average model score):")
for i, cls in enumerate(CLASSES):
    avg_score = probs[:, i].mean()
    print(f"  {cls:<22}: avg confidence = {avg_score:.3f}")

# ── Graphs ───────────────────────────────────────────────────────────────────
f1_per_class = f1_score(y_test, y_pred, average=None, zero_division=0)
macro_f1     = f1_score(y_test, y_pred, average="macro", zero_division=0)

plt.figure(figsize=(16, 4))

# Graph 1 — Per-class F1 Bar Chart
plt.subplot(1, 3, 1)
bars = plt.bar(CLASSES, f1_per_class,
               color=["#FC6736" if f < 0.85 else "#2E7D32" for f in f1_per_class])
plt.title("Per-Class F1 Score", fontweight="bold")
plt.ylim(0, 1.05)
plt.xticks(rotation=20, ha="right", fontsize=8)
plt.axhline(y=macro_f1, color="blue", linestyle="--",
            label=f"Macro-F1 ({macro_f1:.3f})")
plt.legend(fontsize=8)
for bar, val in zip(bars, f1_per_class):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f"{val:.2f}", ha="center", va="bottom", fontsize=8)
plt.ylabel("F1 Score")

# Graph 2 — Average Confidence per Class
plt.subplot(1, 3, 2)
avg_scores = [probs[:, i].mean() for i in range(len(CLASSES))]
bars2 = plt.bar(CLASSES, avg_scores, color="#1565C0")
plt.title("Avg Model Confidence per Class", fontweight="bold")
plt.ylim(0, 1.0)
plt.xticks(rotation=20, ha="right", fontsize=8)
for bar, val in zip(bars2, avg_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f"{val:.2f}", ha="center", va="bottom", fontsize=8)
plt.ylabel("Average Sigmoid Score")

# Graph 3 — True vs Predicted Label Counts
plt.subplot(1, 3, 3)
true_counts = y_test.sum(axis=0)
pred_counts = y_pred.sum(axis=0)
x = np.arange(len(CLASSES))
width = 0.35
plt.bar(x - width/2, true_counts, width, label="True labels",     color="#2E7D32")
plt.bar(x + width/2, pred_counts, width, label="Predicted labels", color="#FC6736")
plt.title("True vs Predicted Label Counts", fontweight="bold")
plt.xticks(x, CLASSES, rotation=20, ha="right", fontsize=8)
plt.legend(fontsize=8)
plt.ylabel("Count")

plt.suptitle(f"Model Evaluation — Fine-tuned MobileNetV2 (Macro-F1: {macro_f1:.3f})",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("model_evaluation_graphs.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nGraphs saved as model_evaluation_graphs.png")