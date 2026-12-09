import json, os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import hamming_loss
from config import CLASSES, THRESHOLD, MODELS_DIR
from data_multilabel import make_dataset

MODEL_PATH = os.path.join(MODELS_DIR, "mobilenet_ft_multilabel.keras")
HISTORY = "results/mobilenet_ft_history.json"      # saved by the finetune.py patch (optional)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
test_ds, y_test = make_dataset("test"); y_test = y_test.astype(int)
val_ds, y_val = make_dataset("val");   y_val = y_val.astype(int)
p_test = model.predict(test_ds, verbose=0)
p_val = model.predict(val_ds, verbose=0)

def bce(y, p, axis=None):                           # binary cross-entropy (the training loss)
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return (-(y * np.log(p) + (1 - y) * np.log(1 - p))).mean(axis=axis)

# ---- numbers for every kind of loss ----
print(f"Val  BCE loss   : {bce(y_val, p_val):.4f}")
print(f"Test BCE loss   : {bce(y_test, p_test):.4f}")
print(f"Test Hamming    : {hamming_loss(y_test, (p_test >= THRESHOLD).astype(int)):.4f}  (threshold {THRESHOLD})")
for c, l in zip(CLASSES, bce(y_test, p_test, axis=0)): print(f"  BCE {c:<20}{l:.4f}")

fig, ax = plt.subplots(2, 2, figsize=(13, 8))

# 1. Training vs validation loss per epoch (overfitting check)
a = ax[0, 0]
if os.path.exists(HISTORY):
    h = json.load(open(HISTORY))
    a.plot(h["loss"], label="Train loss"); a.plot(h["val_loss"], label="Val loss")
    a.set_xlabel("Epoch"); a.legend()
else:
    a.text(0.5, 0.5, "No history file.\nSave history.history to JSON\nin finetune.py / train.py", ha="center")
a.set_title("Train vs validation loss")

# 2. Test BCE loss per class (which class is hardest)
a = ax[0, 1]
per_class = bce(y_test, p_test, axis=0)
bars = a.bar(CLASSES, per_class, color="#1565C0")
a.set_title("Test BCE loss per class"); a.tick_params(axis="x", rotation=25, labelsize=8)
for b, v in zip(bars, per_class): a.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

# 3. Hamming loss vs threshold (shows where the threshold should be)
a = ax[1, 0]
ts = np.arange(0.05, 0.96, 0.05)
a.plot(ts, [hamming_loss(y_val, (p_val >= t).astype(int)) for t in ts], label="Validation")
a.plot(ts, [hamming_loss(y_test, (p_test >= t).astype(int)) for t in ts], label="Test")
a.axvline(THRESHOLD, color="red", linestyle=":", label=f"Current {THRESHOLD}")
a.set_xlabel("Threshold"); a.set_ylabel("Hamming loss"); a.legend(); a.set_title("Hamming loss vs threshold")

# 4. Per-image loss distribution (finds the individual images the model gets badly wrong)
a = ax[1, 1]
img_loss = bce(y_test, p_test, axis=1)
a.hist(img_loss, bins=20, color="#FC6736")
a.set_xlabel("BCE loss of one image"); a.set_ylabel("Images"); a.set_title("Per-image test loss")
worst = np.argsort(img_loss)[-5:][::-1]
print("Worst 5 test images (row index in test.csv):", worst.tolist())

plt.tight_layout(); plt.savefig("loss_graphs.png", dpi=150); plt.show()