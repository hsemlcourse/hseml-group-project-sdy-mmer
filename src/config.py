"""Project-level paths and reproducibility constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

REPORT_DIR = PROJECT_ROOT / "report"
REPORT_IMAGES_DIR = REPORT_DIR / "images"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
TARGET_COLUMN = "target"
ID_COLUMN = "id"
CLASS_LABELS = tuple(f"Class_{index}" for index in range(1, 10))
