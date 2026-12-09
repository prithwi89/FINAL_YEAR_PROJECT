"""Transfer learning: MobileNetV2 (frozen ImageNet backbone). Multi-label by default; add --single for softmax."""
import sys
from train import run
if __name__ == "__main__":
    run("mobilenet", multilabel="--single" not in sys.argv, epochs=30)
