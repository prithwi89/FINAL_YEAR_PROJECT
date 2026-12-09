import json, os, time
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, hamming_loss, accuracy_score
from config import THRESHOLD, IMG_SIZE
from data_multilabel import make_dataset

path = "models/mobilenet_ft_multilabel.keras"
model = tf.keras.models.load_model(path, compile=False)
test_ds, y_test = make_dataset("test")
yt = y_test.astype(int)
yp = (model.predict(test_ds, verbose=0) >= THRESHOLD).astype(int)

x = np.random.rand(1, *IMG_SIZE, 3).astype("float32")
for _ in range(5): model(x, training=False)
t0 = time.perf_counter()
for _ in range(50): model(x, training=False)

res = {"model": "mobilenet_ft", "mode": "multilabel",
          "hamming_loss": float(hamming_loss(yt, yp)),
          "subset_accuracy": float(accuracy_score(yt, yp)),
          "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
          "params": int(model.count_params()),
          "size_mb": round(os.path.getsize(path) / 1e6, 2),
          "ms_per_image": round((time.perf_counter() - t0) / 50 * 1000, 2)}
os.makedirs("results", exist_ok=True)
json.dump(res, open("results/mobilenet_ft_multilabel.json", "w"), indent=2)
print(res)