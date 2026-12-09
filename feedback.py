"""Human-in-the-loop corrections: save wrong predictions, remember them, trigger retraining."""
import json, os, subprocess, sys, time
import numpy as np
import pandas as pd
import tensorflow as tf
from config import CLASSES, MODELS_DIR

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
FB_DIR      = os.path.join(PROJECT_DIR, "feedback")
IMG_DIR     = os.path.join(FB_DIR, "images")
CSV_PATH    = os.path.join(FB_DIR, "feedback.csv")
STATUS_PATH = os.path.join(FB_DIR, "status.json")
LOCK_PATH   = os.path.join(FB_DIR, "retrain.lock")
LOG_PATH    = os.path.join(FB_DIR, "retrain.log")
LIVE_MODEL  = os.path.join(PROJECT_DIR, "models", "mobilenet_ft_multilabel_live.keras")
SIM_THRESHOLD = 0.92

WORDS = {"Dusty": ["dust", "dirt", "dirty", "soil", "mud"],
         "Bird-drop": ["bird", "dropping"],
         "Snow-Covered": ["snow"],
         "Physical-Damage": ["crack", "broken", "physical"],
         "Electrical-damage": ["electrical", "hot spot", "hotspot", "burn", "diode"],
         "Clean": ["clean", "no defect", "no damage"]}


def parse_text(text):
    t = text.lower()
    return [c for c, ws in WORDS.items() if any(w in t for w in ws)]


_cache = {}
def embed(model, last_conv, x):
    """L2-normalised feature vector (global-average of the last conv layer)."""
    if id(model) not in _cache:
        feat = tf.keras.layers.GlobalAveragePooling2D()(model.get_layer(last_conv).output)
        _cache[id(model)] = (model, tf.keras.Model(model.inputs, feat))   # keep model alive so id() is not reused
    v = _cache[id(model)][1].predict(x, verbose=0)[0]
    return v / (np.linalg.norm(v) + 1e-8)


def _mem_path(tag):
    return os.path.join(FB_DIR, f"memory_{tag}.npz")


def lookup(tag, emb):
    p = _mem_path(tag)
    if not os.path.exists(p):
        return None
    d = np.load(p)
    sims = d["emb"] @ emb
    i = int(np.argmax(sims))
    if sims[i] >= SIM_THRESHOLD:
        return [c for c, v in zip(CLASSES, d["lab"][i]) if v], float(sims[i])
    return None


def save_correction(pil_img, labels, note, emb, tag):
    os.makedirs(IMG_DIR, exist_ok=True)
    path = os.path.abspath(os.path.join(IMG_DIR, f"fb_{int(time.time() * 1000)}.png"))
    pil_img.convert("RGB").save(path)
    hot = [int(c in labels) for c in CLASSES]
    row = pd.DataFrame([[path] + hot + [note, tag]], columns=["path"] + CLASSES + ["note", "model"])
    row.to_csv(CSV_PATH, mode="a", header=not os.path.exists(CSV_PATH), index=False)
    p = _mem_path(tag)
    if os.path.exists(p):
        d = np.load(p)
        E, L = np.vstack([d["emb"], emb]), np.vstack([d["lab"], hot])
    else:
        E, L = emb[None], np.array([hot])
    np.savez(p, emb=E, lab=L)


# ---------- background retraining ----------
def read_status():
    try:
        return json.load(open(STATUS_PATH))
    except Exception:
        return {}


def is_running():
    """A lock file younger than 3 hours means a retraining job is active."""
    return os.path.exists(LOCK_PATH) and time.time() - os.path.getmtime(LOCK_PATH) < 3 * 3600


def start_retrain(base_model_path):
    """Start retrain_from_feedback.py in a separate process. Returns False if one is already running
    (the running job will pick up the new correction when it finishes its current round)."""
    if is_running():
        return False
    os.makedirs(FB_DIR, exist_ok=True)
    open(LOCK_PATH, "w").write(str(time.time()))
    json.dump({"state": "running", "message": "Retraining started..."}, open(STATUS_PATH, "w"))
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.Popen([sys.executable, "retrain_from_feedback.py", base_model_path], cwd=here,
                     stdout=open(LOG_PATH, "a",encoding="utf-8"), stderr=subprocess.STDOUT)
    return True