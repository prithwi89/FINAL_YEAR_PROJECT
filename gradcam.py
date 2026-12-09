"""Grad-CAM explainability (report Sec. 6.1 d, Sec. 8 step 4)."""
import numpy as np
import tensorflow as tf
from PIL import Image
from matplotlib import colormaps


def make_gradcam(model, x, last_conv_name, class_idx=None):
    """x: (1,H,W,3) float 0-1. Returns (heatmap 0-1, class_idx used)."""
    grad_model = tf.keras.Model(model.inputs, [model.get_layer(last_conv_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0])
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), class_idx


def overlay(pil_img, cam, alpha=0.4):
    pil_img = pil_img.convert("RGB")
    heat = Image.fromarray(np.uint8(255 * cam)).resize(pil_img.size, Image.BILINEAR)
    heat = (colormaps["jet"](np.array(heat) / 255.0)[..., :3] * 255).astype("uint8")
    return Image.fromarray(np.uint8((1 - alpha) * np.array(pil_img) + alpha * heat))
