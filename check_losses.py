import os
import numpy as np
import pandas as pd
import tensorflow as tf
from config import CLASSES, THRESHOLD, MODELS_DIR, LABELS_DIR
from data_multilabel import make_dataset

MODEL_PATH = os.path.join(MODELS_DIR, "mobilenet_ft_multilabel.keras")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

tr_ds, y_tr = make_dataset("train")      # no augmentation, no shuffle
val_ds, y_val = make_dataset("val")
test_ds, y_test = make_dataset("test")
y_tr, y_val, y_test = (y.astype(int) for y in (y_tr, y_val, y_test))
p_tr = model.predict(tr_ds, verbose=0)
p_val = model.predict(val_ds, verbose=0)
p_test = model.predict(test_ds, verbose=0)

def bce(y, p, axis=None):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return (-(y * np.log(p) + (1 - y) * np.log(1 - p))).mean(axis=axis)

# A. My BCE must match Keras (difference should be tiny)
model.compile(loss="binary_crossentropy")
print(f"A. Keras test loss: {model.evaluate(test_ds, verbose=0):.4f} | mine: {bce(y_test, p_test):.4f}")

# B. Overfitting check
print(f"B. BCE  train {bce(y_tr, p_tr):.4f} | val {bce(y_val, p_val):.4f} | test {bce(y_test, p_test):.4f}")

# C. Worst 5 test images
img_loss = bce(y_test, p_test, axis=1)
worst = np.argsort(img_loss)[-5:][::-1]
df = pd.read_csv(os.path.join(LABELS_DIR, "test.csv"))
print("C. Worst test images:")
for i in worst:
    true = [c for c, v in zip(CLASSES, y_test[i]) if v]
    pred = {c: round(float(p), 2) for c, p in zip(CLASSES, p_test[i]) if p >= 0.10}
    print(f"   {df.path[i]} | loss {img_loss[i]:.2f} | true {true} | pred {pred}")