"""All models in one place. Inputs are images scaled to 0-1. Every model is a flat functional
model (so Grad-CAM can reach the last conv layer) and has a 6-unit head:
  multilabel=True  -> sigmoid + binary cross-entropy  (proposed system)
  multilabel=False -> softmax + categorical cross-entropy (baseline)"""
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from config import IMG_SIZE, NUM_CLASSES

LAST_CONV = {"custom": "last_conv", "mobilenet": "out_relu", "efficientnet": "top_activation"}


def _head(x, multilabel):
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    return layers.Dense(NUM_CLASSES, activation="sigmoid" if multilabel else "softmax", name="predictions")(x)


def _pretrained(cls, x, weights):
    try:
        base = cls(weights=weights, include_top=False, input_tensor=x)
    except Exception as e:  # e.g. no internet to download ImageNet weights
        print(f"[warn] could not load '{weights}' weights ({e}); using random init")
        base = cls(weights=None, include_top=False, input_tensor=x)
    base.trainable = False  # frozen feature extractor, as in the earlier transfer-learning scripts
    return base


def build_model(name="custom", multilabel=True, weights="imagenet"):
    inp = layers.Input(shape=(*IMG_SIZE, 3))
    if name == "custom":
        x = inp
        for i, f in enumerate([32, 64, 128]):
            x = layers.Conv2D(f, 3, activation="relu", name=f"conv_{i}" if i < 2 else "last_conv")(x)
            x = layers.MaxPooling2D(2)(x)
        x = layers.Flatten()(x)
    elif name == "mobilenet":
        x = layers.Rescaling(2.0, offset=-1.0)(inp)           # MobileNetV2 expects [-1, 1]
        x = _pretrained(MobileNetV2, x, weights).output
        x = layers.GlobalAveragePooling2D()(x)
    elif name == "efficientnet":
        x = layers.Rescaling(255.0)(inp)                       # EfficientNet expects [0, 255]
        x = _pretrained(EfficientNetB0, x, weights).output
        x = layers.GlobalAveragePooling2D()(x)
    else:
        raise ValueError(name)

    model = Model(inp, _head(x, multilabel), name=f"{name}_{'multilabel' if multilabel else 'single'}")
    if multilabel:
        model.compile(optimizer="adam", loss="binary_crossentropy",
                      metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                               tf.keras.metrics.AUC(name="auc", multi_label=True),
                               tf.keras.metrics.Precision(name="precision"),
                               tf.keras.metrics.Recall(name="recall")])
    else:
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model
