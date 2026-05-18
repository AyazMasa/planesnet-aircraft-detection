from pathlib import Path


RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "planesnet"
PLANESNET_JSON = DATA_DIR / "planesnet.json"
PLANESNET_IMAGE_DIR = DATA_DIR / "planesnet"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"

HOG_LINEAR_SVM_MODEL_PATH = MODELS_DIR / "hog_linear_svm.joblib"
CLASSICAL_MODEL_PATH = MODELS_DIR / "hog_color_random_forest.joblib"
CLASSICAL_THRESHOLD_PATH = RESULTS_DIR / "classical_threshold.txt"
CNN_MODEL_PATH = MODELS_DIR / "cnn_planesnet.keras"
CNN_THRESHOLD_PATH = RESULTS_DIR / "cnn_threshold.txt"

IMAGE_HEIGHT = 20
IMAGE_WIDTH = 20
IMAGE_CHANNELS = 3
INPUT_SHAPE = (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)

# Use None for the full PlanesNet dataset. Set an integer for a stratified subset.
MAX_SAMPLES = None

NORMALIZE_IMAGES = True
RESIZE_IMAGES = False

TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

CLASS_NAMES = {
    0: "no-plane",
    1: "plane",
}

APPLY_GAUSSIAN_BLUR = False
GAUSSIAN_SIGMA = 0.75

HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (4, 4)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"

CLASSICAL_REQUIRED_THRESHOLDS = {
    "sensitivity_recall": 0.82,
    "specificity": 0.80,
    "f1_score": 0.80,
    "auc_roc": 0.85,
    "accuracy": 0.85,
}

CNN_BATCH_SIZE = 64
CNN_EPOCHS = 40
CNN_LEARNING_RATE = 0.001
CNN_THRESHOLD_MIN = 0.25
CNN_THRESHOLD_MAX = 0.75
CNN_THRESHOLD_STEP = 0.01

CNN_REQUIRED_THRESHOLDS = {
    "sensitivity_recall": 0.92,
    "specificity": 0.90,
    "f1_score": 0.90,
    "accuracy": 0.94,
    "auc_roc": 0.94,
}


def ensure_directories():
    """Create output folders used by all scripts."""
    for path in (FIGURES_DIR, MODELS_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
