from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

# Dataset configuration
DATA_PATH = DATA_DIR / "dataset_12000_records.csv"
TARGET = "Readmitted_30_Days"
ID_COLUMN = "Patient_ID"

# Experiment configuration
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Columns to review for possible data leakage.
# Whether these are leakage depends on the intended prediction time.
LEAKAGE_REVIEW_COLUMNS = [
    "Length_of_Stay",
    "ICU_Admission",
    "Emergency_Admission"
]

# Create required directories
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)