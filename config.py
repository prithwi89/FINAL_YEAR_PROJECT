"""Shared settings. Change paths with environment variables instead of editing code."""
"""import os

CLASSES = ['Bird-drop', 'Clean', 'Dusty', 'Electrical-damage', 'Physical-Damage', 'Snow-Covered']
NUM_CLASSES = len(CLASSES)

# Dataset root containing train/ val/ test/ -> one sub-folder per class
DATA_DIR = os.environ.get("SOLAR_DATA_DIR", r"D:\DATASETS\DATASET-1")
LABELS_DIR = os.environ.get("SOLAR_LABELS_DIR", "labels")     # multi-hot CSVs live here
MODELS_DIR = "models"
RESULTS_DIR = "results"

IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42
THRESHOLD = 0.25            # sigmoid threshold for multi-label prediction (report, Sec. 5)
UNKNOWN_MAX_PROB = 0.30    # if the highest score is below this -> "unknown / not a solar panel"
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')

# Priority used by the chatbot / report (most urgent first)
PRIORITY = ['Electrical-damage', 'Physical-Damage', 'Bird-drop', 'Snow-Covered', 'Dusty', 'Clean']
"""

"""Shared settings. Change paths with environment variables instead of editing code."""
import os

CLASSES = ['Bird-drop', 'Clean', 'Dusty', 'Electrical-damage', 'Physical-Damage', 'Snow-Covered']
NUM_CLASSES = len(CLASSES)

# Dataset root containing train/ val/ test/ -> one sub-folder per class
DATA_DIR = os.environ.get("SOLAR_DATA_DIR", r"D:\DATASETS\DATASET-1")
LABELS_DIR = os.environ.get("SOLAR_LABELS_DIR", "labels")     # multi-hot CSVs live here
MODELS_DIR = "models"
RESULTS_DIR = "results"

IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42

# Default global threshold fallback
THRESHOLD = 0.25            # sigmoid threshold for multi-label prediction (report, Sec. 5)

# Class-specific thresholds to fine-tune sensitivity and suppress cross-class false positives
CLASS_THRESHOLDS = {
    'Bird-drop': 0.30,
    'Clean': 0.35,
    'Dusty': 0.30,
    'Electrical-damage': 0.45,  # Higher threshold to prevent false alarms from shading/stains
    'Physical-Damage': 0.25,    # Higher threshold to avoid warping/texture confusion
    'Snow-Covered': 0.30
}

UNKNOWN_MAX_PROB = 0.25    # if the highest score is below this -> "unknown / not a solar panel"
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')

# Priority used by the chatbot / report (most urgent first)
PRIORITY = ['Electrical-damage', 'Physical-Damage', 'Bird-drop', 'Snow-Covered', 'Dusty', 'Clean']

