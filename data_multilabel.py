"""tf.data pipeline for the multi-label (multi-hot) CSVs made by make_multilabel_csv.py."""
import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from config import CLASSES, DATA_DIR, LABELS_DIR, IMG_SIZE, BATCH, SEED

AUTOTUNE = tf.data.AUTOTUNE

augment = tf.keras.Sequential([
       layers.RandomFlip("horizontal_and_vertical"),
       layers.RandomRotation(0.08),
       layers.RandomZoom((-0.3, 0.1)),
       layers.RandomContrast(0.2),
       layers.RandomBrightness(0.2, value_range=(0, 1)),
       layers.RandomTranslation(0.1, 0.1, fill_mode="nearest")
])


def _load(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    return tf.cast(img, tf.float32) / 255.0, label


def make_dataset(split, training=False):
    """Returns (dataset, y_true). Test/val sets are NOT shuffled so y_true matches predictions."""
    df = pd.read_csv(os.path.join(LABELS_DIR, f"{split}.csv"))
    paths = [os.path.join(DATA_DIR, p) for p in df["path"]]
    y = df[CLASSES].values.astype("float32")
    ds = tf.data.Dataset.from_tensor_slices((paths, y))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(_load, num_parallel_calls=AUTOTUNE).batch(BATCH)
    if training:
        ds = ds.map(lambda x, t: (augment(x, training=True), t), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE), y
