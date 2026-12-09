"""Find the solar panel in a photo and crop to it (used by 'Panel focus mode')."""
import os
os.environ.setdefault("USE_TF", "0")          # transformers: use PyTorch only
import numpy as np
from PIL import Image, ImageDraw

MODEL_ID = "google/owlvit-base-patch32"
QUERIES = ["a photo of a solar panel", "a photovoltaic module"]
MIN_SCORE = 0.08      # lower = finds more panels, but more false boxes
PAD = 0.04            # margin around the box
MIN_AREA = 0.03       # ignore boxes smaller than 3% of the image

_cache = {}


def _load():
    if "m" not in _cache:
        from transformers import OwlViTProcessor, OwlViTForObjectDetection
        _cache["p"] = OwlViTProcessor.from_pretrained(MODEL_ID)
        _cache["m"] = OwlViTForObjectDetection.from_pretrained(MODEL_ID).eval()
    return _cache["p"], _cache["m"]


def find_panel(pil_img):
    """Returns (image_to_classify, box). box = (x0, y0, x1, y1) in pixels,
    or None when no panel was found (then the full image is returned)."""
    import torch
    img = pil_img.convert("RGB")
    W, H = img.size
    try:
        proc, model = _load()
        inputs = proc(text=[QUERIES], images=img, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs)
    except Exception as e:
        print("[panel_detect] failed:", e)
        return img, None

    scores = torch.sigmoid(out.logits[0]).max(dim=-1).values.numpy()
    boxes = out.pred_boxes[0].numpy()                 # cx, cy, w, h (0-1)
    if scores.max() < MIN_SCORE:
        return img, None
    keep = scores >= max(MIN_SCORE, 0.5 * scores.max())
    cx, cy, w, h = boxes[keep].T
    x0, y0 = np.clip((cx - w / 2).min(), 0, 1), np.clip((cy - h / 2).min(), 0, 1)
    x1, y1 = np.clip((cx + w / 2).max(), 0, 1), np.clip((cy + h / 2).max(), 0, 1)
    if (x1 - x0) * (y1 - y0) < MIN_AREA:
        return img, None
    px, py = PAD * (x1 - x0), PAD * (y1 - y0)
    box = (int(max(0, x0 - px) * W), int(max(0, y0 - py) * H),
           int(min(1, x1 + px) * W), int(min(1, y1 + py) * H))
    if box[2] - box[0] < 32 or box[3] - box[1] < 32:
        return img, None
    return img.crop(box), box


def draw_box(pil_img, box, color=(46, 204, 113)):
    im = pil_img.convert("RGB").copy()
    ImageDraw.Draw(im).rectangle(box, outline=color, width=max(3, im.size[0] // 150))
    return im