"""Inference helpers shared by the web app and command line."""
import os, sys
import numpy as np
import tensorflow as tf
from PIL import Image
from config import CLASSES, IMG_SIZE, THRESHOLD, UNKNOWN_MAX_PROB, MODELS_DIR


def load_model(path):
    return tf.keras.models.load_model(path, compile=False)


def preprocess(pil_img):
    arr = np.asarray(pil_img.convert("RGB"), dtype="float32")
    arr = tf.image.resize(arr, IMG_SIZE).numpy()      # same resize as training
    return arr[None] / 255.0


def predict(model, pil_img, multilabel=True):
    """Returns dict: scores, detected (list), unknown (bool)."""
    probs = model.predict(preprocess(pil_img), verbose=0)[0]
    scores = {c: float(p) for c, p in zip(CLASSES, probs)}
    # "unknown / not a solar panel" check: no label is even moderately confident
    if probs.max() < UNKNOWN_MAX_PROB:
        return {"scores": scores, "detected": [], "unknown": True}
    if multilabel:
        detected = [c for c in CLASSES if scores[c] >= THRESHOLD] or [CLASSES[int(probs.argmax())]]
        defects = [c for c in detected if c != "Clean"]
        detected = defects if defects else ["Clean"]      # 'Clean' never co-occurs with a defect
    else:
        detected = [CLASSES[int(probs.argmax())]]
    return {"scores": scores, "detected": detected, "unknown": False}


if __name__ == "__main__":      # python predict.py image.jpg [models/custom_multilabel.keras]
    from models import LAST_CONV
    img_path = sys.argv[1]
    mpath = sys.argv[2] if len(sys.argv) > 2 else os.path.join(MODELS_DIR, "custom_multilabel.keras")
    out = predict(load_model(mpath), Image.open(img_path), multilabel="multilabel" in mpath)
    print("UNKNOWN / not a solar panel" if out["unknown"] else f"Detected: {out['detected']}")
    for c, s in out["scores"].items():
        print(f"  {c:<20}{s:.2f}")
