"""Collect results/*.json into one table: accuracy/F1, size and speed (report Sec. 8, step 3)."""
import glob, json, os
import pandas as pd
import matplotlib.pyplot as plt
from config import RESULTS_DIR

rows = []
for f in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json"))):
    r = json.load(open(f))
    rows.append({"model": r["model"], "mode": r["mode"], "macro_F1": round(r["macro_f1"], 4),
                 "hamming_loss": round(r.get("hamming_loss", float("nan")), 4),
                 "accuracy": round(r.get("accuracy", r.get("subset_accuracy", float("nan"))), 4),
                 "params_M": round(r["params"] / 1e6, 2), "size_MB": r["size_mb"], "ms_per_img": r["ms_per_image"]})
df = pd.DataFrame(rows)
print(df.to_string(index=False))
df.to_csv(os.path.join(RESULTS_DIR, "comparison.csv"), index=False)

ml = df[df["mode"] == "multilabel"]
if len(ml):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
    for a, col in zip(ax, ["macro_F1", "size_MB", "ms_per_img"]):
        a.bar(ml["model"], ml[col]); a.set_title(col)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "comparison.png"))
