"""Transfer learning: EfficientNetB0 (frozen ImageNet backbone). Multi-label by default; add --single for softmax.
(The old script used 4 output classes - the dataset has 6.)"""
import sys
from train import run
if __name__ == "__main__":
    run("efficientnet", multilabel="--single" not in sys.argv, epochs=30)
