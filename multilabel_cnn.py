"""Multi-label upgrade: same CNN backbone, 6-unit SIGMOID + binary cross-entropy.
Run make_multilabel_csv.py first. Reports per-class precision/recall/F1 and Hamming loss."""
from train import run
if __name__ == "__main__":
    run("custom", multilabel=True, epochs=20)
    