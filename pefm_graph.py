"""import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

# ── Graph 1: Per-class F1 Bar Chart ─────────────────────────────────────────
f1_per_class = f1_score(y_test, y_pred, average=None, zero_division=0)

plt.figure(figsize=(16, 4))

plt.subplot(1, 3, 1)
bars = plt.bar(CLASSES, f1_per_class, color=["#FC6736" if f < 0.85 else "#2E7D32" for f in f1_per_class])
plt.title("Per-Class F1 Score", fontweight="bold")
plt.ylim(0, 1.05)
plt.xticks(rotation=20, ha="right", fontsize=8)
plt.axhline(y=0.902, color="blue", linestyle="--", label="Macro-F1 (0.902)")
plt.legend(fontsize=8)
for bar, val in zip(bars, f1_per_class):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f"{val:.2f}", ha="center", va="bottom", fontsize=8)
plt.ylabel("F1 Score")

# ── Graph 2: Confidence Score per Class ─────────────────────────────────────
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

# ── Graph 3: Confusion Matrix (best-class view) ──────────────────────────────
plt.subplot(1, 3, 3)
# for multi-label we show true vs predicted count per class
true_counts  = y_test.sum(axis=0)
pred_counts  = y_pred.sum(axis=0)
"x = np.arange(len(CLASSES))
width = 0.35
plt.bar(x - width/2, true_counts,  width, label="True labels",      color="#2E7D32")
plt.bar(x + width/2, pred_counts,  width, label="Predicted labels",  color="#FC6736")
plt.title("True vs Predicted Label Counts", fontweight="bold")
plt.xticks(x, CLASSES, rotation=20, ha="right", fontsize=8)
plt.legend(fontsize=8)
plt.ylabel("Count")

plt.suptitle("Model Evaluation — Fine-tuned MobileNetV2 (Macro-F1: 0.902)",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("model_evaluation_graphs.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nGraphs saved as model_evaluation_graphs.png")"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import f1_score, hamming_loss, accuracy_score, confusion_matrix
from config import CLASSES, THRESHOLD, MODELS_DIR
from data_multilabel import make_dataset

# ── Load model and test data ────────────────────────────────────────────────
MODEL_PATH = os.path.join(MODELS_DIR, "mobilenet_ft_multilabel.keras")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
test_ds, y_test = make_dataset("test")
y_test = y_test.astype(int)
probs = model.predict(test_ds, verbose=0)
y_pred = (probs >= THRESHOLD).astype(int)          # same rule as train.py

# ── Metrics computed from the data (nothing hard-coded) ─────────────────────
f1_per_class = f1_score(y_test, y_pred, average=None, zero_division=0)
macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
print(f"Test macro-F1: {macro_f1:.3f} | Hamming loss: {hamming_loss(y_test, y_pred):.3f} "
      f"| Exact-match acc: {accuracy_score(y_test, y_pred):.3f} | threshold: {THRESHOLD}")
single_label = bool((y_test.sum(axis=1) == 1).all())
x = np.arange(len(CLASSES))

fig, ax = plt.subplots(2, 2, figsize=(14, 9))

# Graph 1: per-class F1
a = ax[0, 0]
bars = a.bar(CLASSES, f1_per_class, color=["#FC6736" if f < 0.85 else "#2E7D32" for f in f1_per_class])
a.axhline(macro_f1, color="blue", linestyle="--", label=f"Macro-F1 (test) = {macro_f1:.3f}")
a.set_ylim(0, 1.08); a.set_ylabel("F1 score"); a.legend(fontsize=8)
a.set_title("Per-class F1 (green >= 0.85, orange < 0.85)", fontweight="bold")
a.tick_params(axis="x", rotation=20, labelsize=8)
for b, v in zip(bars, f1_per_class):
    a.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)

# Graph 2: mean sigmoid score when the class IS present vs ABSENT
a = ax[0, 1]
pos = [probs[y_test[:, i] == 1, i].mean() for i in range(len(CLASSES))]
neg = [probs[y_test[:, i] == 0, i].mean() for i in range(len(CLASSES))]
w = 0.38
a.bar(x - w / 2, pos, w, label="Class present", color="#2E7D32")
a.bar(x + w / 2, neg, w, label="Class absent", color="#9E9E9E")
a.axhline(THRESHOLD, color="red", linestyle=":", label=f"Threshold {THRESHOLD}")
a.set_xticks(x); a.set_xticklabels(CLASSES, rotation=20, ha="right", fontsize=8)
a.set_ylim(0, 1.0); a.set_ylabel("Mean sigmoid score"); a.legend(fontsize=8)
a.set_title("Model Score: Present vs Absent", fontweight="bold")

# Graph 3: confusion matrix (valid because each test image has one label)
a = ax[1, 0]
if single_label:
    cm = confusion_matrix(y_test.argmax(1), probs.argmax(1), labels=range(len(CLASSES)))
    im = a.imshow(cm, cmap="Blues")
    a.set_xticks(x); a.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
    a.set_yticks(x); a.set_yticklabels(CLASSES, fontsize=8)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            a.text(j, i, cm[i, j], ha="center", va="center",
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xlabel("Predicted (highest score)"); a.set_ylabel("True")
    a.set_title("Confusion Matrix (test set)", fontweight="bold")
else:
    a.axis("off"); a.text(0.5, 0.5, "Test set has multi-label images:\nuse per-class 2x2 matrices instead",
                          ha="center")

# Graph 4: true vs predicted label counts
a = ax[1, 1]
a.bar(x - w / 2, y_test.sum(0), w, label="True labels", color="#2E7D32")
a.bar(x + w / 2, y_pred.sum(0), w, label="Predicted labels", color="#FC6736")
a.set_xticks(x); a.set_xticklabels(CLASSES, rotation=20, ha="right", fontsize=8)
a.set_ylabel("Count"); a.legend(fontsize=8)
a.set_title("True vs Predicted Label Counts", fontweight="bold")

plt.suptitle(f"Fine-tuned MobileNetV2 - Test set (n={len(y_test)}), Macro-F1 = {macro_f1:.3f}",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("model_evaluation_graphs.png", dpi=150, bbox_inches="tight")
plt.show()


