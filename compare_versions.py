"""Previous vs latest accuracy graph.   python compare_versions.py [results_dir]
Reads results/*.json written by train.py / save_ft_results.py and draws grouped bars:
macro-F1, exact-match accuracy and per-label accuracy (1 - Hamming loss) for each version."""
import json, os, sys
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else "results"

def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None

# The earlier MobileNetV2 run only survives in the old comparison.csv, so it is typed in here.
# Replace these numbers if you have the old JSON.
mobilenet_old = {"macro_f1": 0.6759, "subset_accuracy": 0.5789, "hamming_loss": 0.0877}

versions = [("Baseline CNN", load("custom_multilabel.json")),
            ("MobileNetV2\n(earlier run)", mobilenet_old),
            ("MobileNetV2\n(latest run)", load("mobilenet_multilabel.json")),
            ("MobileNetV2\nfine-tuned", load("mobilenet_ft_multilabel.json"))]   # skipped if missing
versions = [(n, r) for n, r in versions if r]

metrics = [("Macro-F1", lambda r: r["macro_f1"]),
           ("Exact-match accuracy", lambda r: r["subset_accuracy"]),
           ("Per-label accuracy", lambda r: 1 - r["hamming_loss"])]
colors = ["#9aa5b1", "#4f7cac", "#1f5f8b", "#2E7D32"]

fig, ax = plt.subplots(figsize=(10, 4.8))
n, w = len(versions), 0.8 / len(versions)
for i, (name, r) in enumerate(versions):
    xs = [j + (i - (n - 1) / 2) * w for j in range(len(metrics))]
    vals = [f(r) for _, f in metrics]
    bars = ax.bar(xs, vals, w, label=name.replace("\n", " "), color=colors[i])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}",
                ha="center", fontsize=8)
ax.set_xticks(range(len(metrics))); ax.set_xticklabels([m for m, _ in metrics])
ax.set_ylim(0, 1.1); ax.set_ylabel("Score (test set)")
ax.set_title("Model accuracy: previous vs latest version (test set, threshold 0.25)", fontweight="bold")
ax.legend(fontsize=8, loc="upper left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig("accuracy_previous_vs_latest.png", dpi=150); plt.show()
