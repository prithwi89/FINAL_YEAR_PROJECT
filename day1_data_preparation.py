"""Day 1 - count images, class distribution (report table 6.2) and sample images."""
import os
import matplotlib.pyplot as plt
from PIL import Image
from config import CLASSES, DATA_DIR, IMG_EXT

counts = {c: {} for c in CLASSES}
print("Image counts:")
for split in ['train', 'val', 'test']:
    total = 0
    for c in CLASSES:
        n = len([f for f in os.listdir(os.path.join(DATA_DIR, split, c)) if f.lower().endswith(IMG_EXT)])
        counts[c][split] = n
        total += n
    print(f"  {split}: {total} images")

grand = sum(sum(v.values()) for v in counts.values())
print(f"\n{'Class':<20}{'Images':>8}{'Share %':>10}")
for c in CLASSES:
    n = sum(counts[c].values())
    print(f"{c:<20}{n:>8}{100 * n / grand:>10.1f}")
print(f"{'Total':<20}{grand:>8}{100.0:>10.1f}")

fig, axes = plt.subplots(1, len(CLASSES), figsize=(20, 4))
for i, cls in enumerate(CLASSES):
    folder = os.path.join(DATA_DIR, 'train', cls)
    img = Image.open(os.path.join(folder, sorted(os.listdir(folder))[0]))
    axes[i].imshow(img); axes[i].set_title(cls, fontsize=8); axes[i].axis('off')
plt.tight_layout(); plt.savefig('sample_images.png'); plt.show()
print("Done!")
