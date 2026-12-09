"""
Build multi-hot label CSVs (labels/train.csv, val.csv, test.csv) from the class folders.

Every image starts with the single label of its folder, e.g. Dusty -> [0,0,1,0,0,0].
Images that carry several defects are listed in labels/extra_labels.csv:

    path,labels
    train/Dusty/img_012.jpg,Dusty;Bird-drop
    val/Bird-drop/img_044.jpg,Bird-drop;Physical-Damage

'labels' is the FULL label set for that image (path is relative to DATA_DIR, use '/').
'Clean' cannot be combined with another label. The script prints how many images
were re-labelled - this is the number the report asks for in Sec. 6.2.
"""
import os
import pandas as pd
from config import CLASSES, DATA_DIR, LABELS_DIR, IMG_EXT

os.makedirs(LABELS_DIR, exist_ok=True)
extra_path = os.path.join(LABELS_DIR, "extra_labels.csv")
if not os.path.exists(extra_path):
    pd.DataFrame(columns=["path", "labels"]).to_csv(extra_path, index=False)
    print(f"Created empty {extra_path} - add multi-defect images there.")

extra = pd.read_csv(extra_path, dtype=str).dropna()
extra_map = {r.path.replace("\\", "/"): [l.strip() for l in r.labels.split(";")] for r in extra.itertuples()}

relabelled, used = 0, set()
for split in ['train', 'val', 'test']:
    rows = []
    for c in CLASSES:
        folder = os.path.join(DATA_DIR, split, c)
        for f in sorted(os.listdir(folder)):
            if not f.lower().endswith(IMG_EXT):
                continue
            rel = f"{split}/{c}/{f}"
            labels = extra_map.get(rel, [c])
            if rel in extra_map:
                used.add(rel)
            bad = [l for l in labels if l not in CLASSES]
            assert not bad, f"Unknown label {bad} for {rel}"
            assert not ("Clean" in labels and len(labels) > 1), f"'Clean' combined with a defect: {rel}"
            if len(labels) > 1:
                relabelled += 1
            rows.append([rel] + [int(k in labels) for k in CLASSES])
    df = pd.DataFrame(rows, columns=["path"] + CLASSES)
    df.to_csv(os.path.join(LABELS_DIR, f"{split}.csv"), index=False)
    print(f"{split}: {len(df)} images, {int((df[CLASSES].sum(axis=1) > 1).sum())} multi-label")

missing = set(extra_map) - used
if missing:
    print("WARNING - paths in extra_labels.csv not found:", sorted(missing)[:5], "...")
print(f"\nImages with more than one label: {relabelled}")
