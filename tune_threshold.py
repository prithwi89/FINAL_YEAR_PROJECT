import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, classification_report
from config import CLASSES
from data_multilabel import make_dataset

model = tf.keras.models.load_model("models/mobilenet_multilabel.keras", compile=False)
val_ds, y_val = make_dataset("val")
test_ds, y_test = make_dataset("test")
y_val, y_test = y_val.astype(int), y_test.astype(int)
p_val = model.predict(val_ds, verbose=0)
p_test = model.predict(test_ds, verbose=0)

best_t, best_f1 = 0.5, -1
for t in np.arange(0.10, 0.61, 0.05):
    f1 = f1_score(y_val, (p_val >= t).astype(int), average="macro", zero_division=0)
    print(f"threshold {t:.2f}   val macro-F1 {f1:.3f}")
    if f1 > best_f1:
        best_t, best_f1 = t, f1

print(f"\nBest threshold (chosen on validation): {best_t:.2f}\n")
print(classification_report(y_test, (p_test >= best_t).astype(int),
                            target_names=CLASSES, zero_division=0))