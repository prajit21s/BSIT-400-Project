
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
INPUT_FILE = DATASET_DIR / "clean_dataset.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
MODELS_DIR = OUTPUT_DIR / "models"

# Actual column names from your dataset
TIMESTAMP_COL = "Time"
SPEED_COL = "Speed"

# Time is recorded in milliseconds
TIME_SCALE_TO_SECONDS = 0.001

TRAIN_RATIO = 0.80
RANDOM_STATE = 42
N_ESTIMATORS = 300

for folder in [OUTPUT_DIR, PLOTS_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)
