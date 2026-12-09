"""Train + evaluate any model.   python train.py --model custom|mobilenet|efficientnet [--single] [--epochs 20]
Saves: models/<tag>.keras, results/<tag>.json, results/<tag>_curves.png"""
import argparse, json, os, time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (classification_report, f1_score, hamming_loss, accuracy_score)
from config import CLASSES, THRESHOLD, MODELS_DIR, RESULTS_DIR, IMG_SIZE
from models import build_model


def run(name="custom", multilabel=True, epochs=20):
    os.makedirs(MODELS_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
    tag = f"{name}_{'multilabel' if multilabel else 'single'}"
    model = build_model(name, multilabel)
    model.summary()

    if multilabel:
        from data_multilabel import make_dataset
        train_ds, _ = make_dataset("train", training=True)
        val_ds, _ = make_dataset("val")
        test_ds, y_true = make_dataset("test")
        y_true = y_true.astype(int)
    else:
        from day2_data_imgGenrtion import train_gen, val_gen, test_gen
        train_ds, val_ds, test_ds, y_true = train_gen, val_gen, test_gen, test_gen.classes

    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    # ---- evaluation ----
    probs = model.predict(test_ds)
    if multilabel:
        y_pred = (probs >= THRESHOLD).astype(int)
        report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
        print(classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0))
        res = {"hamming_loss": float(hamming_loss(y_true, y_pred)),
               "subset_accuracy": float(accuracy_score(y_true, y_pred)),
               "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
               "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}
    else:
        y_pred = probs.argmax(1)
        report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
        print(classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0))
        res = {"accuracy": float(accuracy_score(y_true, y_pred)),
               "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}
    print(res)

    # ---- size / speed (for the model comparison in the report) ----
    path = os.path.join(MODELS_DIR, f"{tag}.keras")
    model.save(path)
    x = np.random.rand(1, *IMG_SIZE, 3).astype("float32")
    for _ in range(5): model(x, training=False)
    t0 = time.perf_counter()
    for _ in range(50): model(x, training=False)
    res.update({"model": name, "mode": "multilabel" if multilabel else "single",
                "params": int(model.count_params()),
                "size_mb": round(os.path.getsize(path) / 1e6, 2),
                "ms_per_image": round((time.perf_counter() - t0) / 50 * 1000, 2),
                "epochs_run": len(history.history["loss"]), "per_class": report})
    with open(os.path.join(RESULTS_DIR, f"{tag}.json"), "w") as f:
        json.dump(res, f, indent=2)

    # ---- curves (Figure 2 in the report) ----
    h = history.history
    acc = "accuracy"
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1); plt.plot(h[acc], label="Train acc"); plt.plot(h["val_" + acc], label="Val acc")
    plt.title("Accuracy"); plt.legend()
    plt.subplot(1, 2, 2); plt.plot(h["loss"], label="Train loss"); plt.plot(h["val_loss"], label="Val loss")
    plt.title("Loss"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"{tag}_curves.png")); plt.close()
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="custom", choices=["custom", "mobilenet", "efficientnet"])
    p.add_argument("--single", action="store_true", help="softmax single-label baseline instead of multi-label")
    p.add_argument("--epochs", type=int, default=20)
    a = p.parse_args()
    run(a.model, multilabel=not a.single, epochs=a.epochs)
