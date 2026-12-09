"""Fine-tune the model on corrected images with augmentation.
python retrain_from_feedback.py"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
BASELINE_F1 = 0.902
import json, os, sys, time
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import f1_score
from config import CLASSES, THRESHOLD, MODELS_DIR, LABELS_DIR
from data_multilabel import make_dataset

import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

FB_CSV      = os.path.join(PROJECT_DIR, "feedback", "feedback.csv")
STATUS      = os.path.join(PROJECT_DIR, "feedback", "status.json")
LOCK        = os.path.join(PROJECT_DIR, "feedback", "retrain.lock")
AUG_DIR     = os.path.join(PROJECT_DIR, "feedback", "augmented")
LIVE        = os.path.join(PROJECT_DIR, "models", "mobilenet_ft_multilabel_live.keras")
REPEAT      = 2       # original corrected image repeated
AUGMENT     = 8       # augmented copies per corrected image
REPLAY      = 1200     # original training images mixed in
EPOCHS      = 4
TOLERANCE   = 0.02
DEFAULT_BASE = os.path.join(PROJECT_DIR, "models", "mobilenet_ft_multilabel.keras")

def write_status(state, message):
    json.dump({"state": state, "message": message,
               "finished": time.time()}, open(STATUS, "w"))


def macro_f1(model, ds, y):
    p = model.predict(ds, verbose=0)
    return f1_score(y, (p >= THRESHOLD).astype(int),
                    average="macro", zero_division=0)


def correct_count(model, ds, y):
    pred = (model.predict(ds, verbose=0) >= THRESHOLD).astype(int)
    return int((pred == y).all(axis=1).sum())


def augment_image(pil_img):
    """Create 8 varied versions of one image — same logic as data_multilabel.py."""
    results = []
    img = pil_img.convert("RGB")
    w, h = img.size

    # 1. horizontal flip
    results.append(ImageOps.mirror(img))

    # 2. vertical flip
    results.append(ImageOps.flip(img))

    # 3. rotate 15°
    results.append(img.rotate(15, expand=False, fillcolor=(0, 0, 0)))

    # 4. rotate -15°
    results.append(img.rotate(-15, expand=False, fillcolor=(0, 0, 0)))

    # 5. rotate 90°
    results.append(img.rotate(90, expand=False, fillcolor=(0, 0, 0)))

    # 6. brightness up (+20%)
    results.append(ImageEnhance.Brightness(img).enhance(1.2))

    # 7. brightness down (-20%)
    results.append(ImageEnhance.Brightness(img).enhance(0.8))

    # 8. contrast up
    results.append(ImageEnhance.Contrast(img).enhance(1.3))

    return results


def build_augmented_csv(fb):
    """
    For every corrected image, generate AUGMENT copies and save them.
    Returns a DataFrame with paths + labels for all originals + augmented copies.
    """
    os.makedirs(AUG_DIR, exist_ok=True)
    rows = []

    for _, row in fb.iterrows():
        src_path = row["path"]
        labels   = {c: row[c] for c in CLASSES}

        # keep original
        rows.append([src_path] + [labels[c] for c in CLASSES])

        # make augmented copies
        try:
            img = Image.open(src_path)
            for i, aug in enumerate(augment_image(img)):
                dst = os.path.join(
                    AUG_DIR,
                    f"aug_{i}_{os.path.basename(src_path)}")
                aug.save(dst)
                rows.append([dst] + [labels[c] for c in CLASSES])
        except Exception as e:
            print(f"[warn] could not augment {src_path}: {e}")

    return pd.DataFrame(rows, columns=["path"] + CLASSES)


def load_feedback():
    """Read feedback.csv and repair paths that point to an old project folder."""
    fb = pd.read_csv(FB_CSV)[["path"] + CLASSES]
    img_dir = os.path.join(PROJECT_DIR, "feedback", "images")
    fixed = []
    for p in fb["path"]:
        if os.path.exists(p):
            fixed.append(p)
        else:
            alt = os.path.join(img_dir, os.path.basename(p))
            fixed.append(alt if os.path.exists(alt) else None)
    fb["path"] = fixed
    missing = int(fb["path"].isna().sum())
    if missing:
        print(f"[warn] {missing} corrected image(s) not found and skipped")
    fb = fb.dropna(subset=["path"]).reset_index(drop=True)
    if fb.empty:
        raise RuntimeError("No corrected images found in feedback/images")
    return fb





def one_round(base_path):
    fb = load_feedback()
    n_original = len(fb)

    aug_df = build_augmented_csv(fb)
    n_aug  = len(aug_df)
    print(f"Corrected images: {n_original}  ->  with augmentation: {n_aug} samples")

    tr     = pd.read_csv(os.path.join(PROJECT_DIR, "labels", "train.csv"))
    replay = tr.sample(min(REPLAY, len(tr)),
                       random_state=int(time.time()) % 1000)
    mixed  = pd.concat([replay] + [aug_df] * REPEAT)
    mixed.to_csv(os.path.join(PROJECT_DIR, "labels", "train_fb.csv"), index=False)
    aug_df.to_csv(os.path.join(PROJECT_DIR, "labels", "fb_only.csv"), index=False)
    print(f"Training set: {len(mixed)} images "
          f"({len(replay)} original + {n_aug * REPEAT} feedback+aug)")

    train_ds, _     = make_dataset("train_fb", training=True)
    val_ds,   y_val = make_dataset("val")
    fb_ds,    y_fb  = make_dataset("fb_only")
    y_val, y_fb     = y_val.astype(int), y_fb.astype(int)

    model = tf.keras.models.load_model(base_path, compile=False)
    f1_before  = macro_f1(model, val_ds, y_val)
    fit_before = correct_count(model, fb_ds, y_fb)

    # ── freeze ALL layers except the final prediction layer ──────────────
    for layer in model.layers:
        layer.trainable = False

    # only the last Dense layer (predictions) is retrained
    pred_layer = model.get_layer("predictions")
    pred_layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="binary_crossentropy")

    model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True)])

    f1_after  = macro_f1(model, val_ds, y_val)
    fit_after = correct_count(model, fb_ds, y_fb)

    print(f"F1 before: {f1_before:.4f}")
    print(f"F1 after:  {f1_after:.4f}")
    print(f"Drop:      {f1_before - f1_after:.4f} (allowed: {TOLERANCE})")

    summary = (
        f"feedback images now right: {fit_after}/{n_aug} "
        f"(before {fit_before}/{n_aug}); "
        f"validation macro-F1 {f1_before:.3f} -> {f1_after:.3f}")

    if f1_after >= max(f1_before - TOLERANCE, BASELINE_F1 - 0.03):
        model.save(LIVE + ".tmp.keras")
        os.replace(LIVE + ".tmp.keras", LIVE)
        write_status("done", "Model updated - " + summary)
        print("✅ Model accepted and saved.")
    else:
        write_status("rejected",
                     "New model rejected (hurt other classes) - " + summary)
        print("❌ Model rejected - old model stays.")


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BASE
    try:
        while True:
            n = len(pd.read_csv(FB_CSV))
            one_round(LIVE if os.path.exists(LIVE) else base)
            if len(pd.read_csv(FB_CSV)) == n:
                break
    except Exception as e:
        write_status("error", f"Retraining failed: {e}")
        raise
    finally:
        if os.path.exists(LOCK):
            os.remove(LOCK)


if __name__ == "__main__":
    main()