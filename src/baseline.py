"""Train a simple reproducible baseline for the Otto classification task."""

from __future__ import annotations

import argparse
import json
import warnings

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLASS_LABELS,
    ID_COLUMN,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.data import (
    build_dataset_summary,
    get_feature_columns,
    load_raw_data,
    validate_otto_data,
)


def build_baseline_pipeline(seed: int = RANDOM_STATE) -> Pipeline:
    """Create a baseline model without feature engineering."""

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(max_iter=1000, random_state=seed, solver="lbfgs"),
            ),
        ]
    )


def fit_model(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> Pipeline:
    """Fit model while silencing benign sklearn floating point warnings."""

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return model.fit(features, target)


def make_train_val_test_split(
    data: pd.DataFrame,
    seed: int = RANDOM_STATE,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a stratified 70/15/15 split from Kaggle train data."""

    temporary_size = val_size + test_size
    train_part, temporary_part = train_test_split(
        data,
        test_size=temporary_size,
        random_state=seed,
        stratify=data[TARGET_COLUMN],
    )
    relative_test_size = test_size / temporary_size
    validation_part, test_part = train_test_split(
        temporary_part,
        test_size=relative_test_size,
        random_state=seed,
        stratify=temporary_part[TARGET_COLUMN],
    )
    return train_part, validation_part, test_part


def evaluate_model(
    model: Pipeline,
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, float]:
    """Evaluate the fitted model on a labeled split."""

    features = frame[feature_columns]
    target = frame[TARGET_COLUMN]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        probabilities = model.predict_proba(features)
        predictions = model.predict(features)
    class_order = list(model.named_steps["model"].classes_)

    return {
        "log_loss": float(log_loss(target, probabilities, labels=class_order)),
        "accuracy": float(accuracy_score(target, predictions)),
        "macro_f1": float(f1_score(target, predictions, average="macro")),
    }


def build_submission(
    model: Pipeline,
    test: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Create a Kaggle-compatible submission frame."""

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        probabilities = model.predict_proba(test[feature_columns])
    probability_frame = pd.DataFrame(
        probabilities,
        columns=model.named_steps["model"].classes_,
    )
    probability_frame = probability_frame.reindex(columns=CLASS_LABELS)
    probability_frame.insert(0, ID_COLUMN, test[ID_COLUMN].to_numpy())
    return probability_frame


def run_baseline(seed: int = RANDOM_STATE) -> dict[str, object]:
    """Train baseline, save artifacts, and return metrics."""

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_raw_data()
    validate_otto_data(data)
    feature_columns = get_feature_columns(data.train)

    train_part, validation_part, holdout_part = make_train_val_test_split(
        data.train,
        seed=seed,
    )

    model = build_baseline_pipeline(seed=seed)
    fit_model(model, train_part[feature_columns], train_part[TARGET_COLUMN])

    metrics = {
        "seed": seed,
        "model": "StandardScaler + LogisticRegression",
        "feature_engineering": "none",
        "split": {
            "train_rows": int(train_part.shape[0]),
            "validation_rows": int(validation_part.shape[0]),
            "holdout_rows": int(holdout_part.shape[0]),
            "strategy": "stratified 70/15/15 split of Kaggle train.csv",
        },
        "validation": evaluate_model(model, validation_part, feature_columns),
        "holdout": evaluate_model(model, holdout_part, feature_columns),
    }

    final_model = build_baseline_pipeline(seed=seed)
    fit_model(final_model, data.train[feature_columns], data.train[TARGET_COLUMN])

    submission = build_submission(final_model, data.test, feature_columns)
    submission.to_csv(PROCESSED_DATA_DIR / "baseline_submission.csv", index=False)
    joblib.dump(final_model, MODELS_DIR / "baseline_logreg.joblib")

    summary = build_dataset_summary(data)
    with (PROCESSED_DATA_DIR / "dataset_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    with (PROCESSED_DATA_DIR / "baseline_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    return metrics


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help="Random seed for splits/model.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""

    args = parse_args()
    metrics = run_baseline(seed=args.seed)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
