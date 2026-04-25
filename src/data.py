"""Data loading and validation helpers for the Otto dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import CLASS_LABELS, ID_COLUMN, RAW_DATA_DIR, TARGET_COLUMN


@dataclass(frozen=True)
class OttoData:
    """Container with the three raw competition files."""

    train: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame


def load_raw_data(raw_dir: Path = RAW_DATA_DIR) -> OttoData:
    """Load raw Kaggle CSV files from data/raw."""

    train = pd.read_csv(raw_dir / "train.csv")
    test = pd.read_csv(raw_dir / "test.csv")
    sample_submission = pd.read_csv(raw_dir / "sampleSubmission.csv")
    return OttoData(train=train, test=test, sample_submission=sample_submission)


def get_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return feature columns ordered by their numeric suffix."""

    feature_columns = [column for column in frame.columns if column.startswith("feat_")]
    return sorted(feature_columns, key=lambda column: int(column.split("_")[1]))


def validate_otto_data(data: OttoData) -> None:
    """Validate the raw Otto files and fail early on structural problems."""

    train_features = get_feature_columns(data.train)
    test_features = get_feature_columns(data.test)

    if train_features != test_features:
        raise ValueError("Train and test feature columns do not match.")

    required_train_columns = {ID_COLUMN, TARGET_COLUMN, *train_features}
    missing_train_columns = required_train_columns - set(data.train.columns)
    if missing_train_columns:
        raise ValueError(f"Missing train columns: {sorted(missing_train_columns)}")

    required_test_columns = {ID_COLUMN, *test_features}
    missing_test_columns = required_test_columns - set(data.test.columns)
    if missing_test_columns:
        raise ValueError(f"Missing test columns: {sorted(missing_test_columns)}")

    submission_columns = [ID_COLUMN, *CLASS_LABELS]
    if list(data.sample_submission.columns) != submission_columns:
        raise ValueError("Sample submission columns do not match Kaggle format.")

    if data.train.isna().any().any() or data.test.isna().any().any():
        raise ValueError("Raw train/test data contain missing values.")

    if data.train[ID_COLUMN].duplicated().any() or data.test[ID_COLUMN].duplicated().any():
        raise ValueError("Raw train/test data contain duplicated ids.")

    train_feature_frame = data.train[train_features]
    test_feature_frame = data.test[test_features]
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in train_feature_frame.dtypes):
        raise TypeError("Train features must be numeric.")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in test_feature_frame.dtypes):
        raise TypeError("Test features must be numeric.")

    if (train_feature_frame.lt(0).any().any() or test_feature_frame.lt(0).any().any()):
        raise ValueError("Feature values must be non-negative counts.")


def build_dataset_summary(data: OttoData) -> dict[str, object]:
    """Build a compact, JSON-serializable dataset profile."""

    feature_columns = get_feature_columns(data.train)
    train_features = data.train[feature_columns]
    test_features = data.test[feature_columns]
    class_counts = data.train[TARGET_COLUMN].value_counts().sort_index()

    return {
        "train_rows": int(data.train.shape[0]),
        "train_columns": int(data.train.shape[1]),
        "test_rows": int(data.test.shape[0]),
        "test_columns": int(data.test.shape[1]),
        "sample_submission_rows": int(data.sample_submission.shape[0]),
        "sample_submission_columns": int(data.sample_submission.shape[1]),
        "feature_count": len(feature_columns),
        "target_class_count": int(data.train[TARGET_COLUMN].nunique()),
        "class_counts": {label: int(count) for label, count in class_counts.items()},
        "train_missing_values": int(data.train.isna().sum().sum()),
        "test_missing_values": int(data.test.isna().sum().sum()),
        "train_duplicate_rows": int(data.train.duplicated().sum()),
        "test_duplicate_rows": int(data.test.duplicated().sum()),
        "train_duplicate_ids": int(data.train[ID_COLUMN].duplicated().sum()),
        "test_duplicate_ids": int(data.test[ID_COLUMN].duplicated().sum()),
        "feature_min": int(min(train_features.min().min(), test_features.min().min())),
        "feature_max": int(max(train_features.max().max(), test_features.max().max())),
        "train_zero_share": float((train_features == 0).sum().sum() / train_features.size),
        "test_zero_share": float((test_features == 0).sum().sum() / test_features.size),
    }
