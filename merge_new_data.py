import os, csv, random, shutil, hashlib
from collections import Counter
from PIL import Image, ImageOps
import imagehash

OLD = r"D:\DATASETS\DATASET-1"
NEW = r"D:\DATASETS\NEW-DATASET"
DRY_RUN = True            # set to False to really copy the files
FLAG_DIST = 8             # new images this close to a val/test image are NOT copied
MAX_PER_CLASS = 200       # cap on new images per class (None = no cap)
MAP = {"bird": "Bird-drop", "clean": "Clean", "dust": "Dusty",
       "electrical damage": "Electrical-damage",
       "physical damage": "Physical-Damage", "snow covered": "Snow-Covered"}
CLASSES = list(MAP.values())
EXT = (".jpg", ".jpeg", ".png", ".bmp")
random.seed(42)

def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def variants(img):
    for flip in (False, True):
        base = ImageOps.mirror(img) if flip else img
        for k in range(4):
            yield base.rotate(90 * k, expand=True)

def files_in(folder):
    for root, _, names in os.walk(folder):
        for n in names:
            if n.lower().endswith(EXT):
                yield os.path.join(root, n)

seen, guard = set(), []
for split in ("train", "val", "test"):
    for c in CLASSES:
        for p in files_in(os.path.join(OLD, split, c)):
            seen.add(md5(p))
            with Image.open(p) as im:
                for v in variants(im.convert("RGB")):
                    guard.append((imagehash.phash(v), p))

cand = {c: [] for c in CLASSES}
flagged, dup = [], 0
for folder in os.listdir(NEW):
    cls = MAP.get(folder.lower().strip())
    if cls is None:
        print("skipping unknown folder:", folder)
        continue
    for p in files_in(os.path.join(NEW, folder)):
        try:
            h = md5(p)
            if h in seen:
                dup += 1
                continue
            with Image.open(p) as im:
                ph = imagehash.phash(im.convert("RGB"))
        except Exception:
            print("unreadable:", p)
            continue
        d, match = min(((ph - g, gp) for g, gp in guard), key=lambda t: t[0])
        if d <= FLAG_DIST:
            flagged.append((cls, p, match, d))
            continue
        seen.add(h)
        cand[cls].append(p)

with open("flagged.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["class", "new_image", "closest_val_or_test_image", "distance"])
    w.writerows(flagged)

print("flagged by distance:", dict(sorted(Counter(x[3] for x in flagged).items())))
print("flagged per class:", dict(Counter(x[0] for x in flagged)))

added = {}
for c in CLASSES:
    files = cand[c]
    if MAX_PER_CLASS and len(files) > MAX_PER_CLASS:
        files = random.sample(files, MAX_PER_CLASS)
    added[c] = len(files)
    if not DRY_RUN:
        dst = os.path.join(OLD, "train", c)
        os.makedirs(dst, exist_ok=True)
        for i, p in enumerate(files):
            shutil.copy2(p, os.path.join(dst, f"new1_{i}_{os.path.basename(p)}"))
print("would add" if DRY_RUN else "added", added, "| exact duplicates:", dup, "| flagged:", len(flagged))