"""Prediction helpers for the CP3 local deployment."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import CLASS_LABELS, MODELS_DIR, PROCESSED_DATA_DIR
from src.experiments import build_experiment_specs, make_features

MODEL_PATH = MODELS_DIR / "final_model.joblib"
SUMMARY_PATH = PROCESSED_DATA_DIR / "experiment_summary.json"
EXPECTED_FEATURES = tuple(f"feat_{index}" for index in range(1, 94))
DEFAULT_FEATURE_SET = "engineered"


def get_final_feature_set(summary_path: Path = SUMMARY_PATH) -> str:
    """Read the feature set used by the saved final model."""

    if not summary_path.exists():
        return DEFAULT_FEATURE_SET

    with summary_path.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    final_model_name = summary.get("final_saved_model")
    specs = {spec.name: spec for spec in build_experiment_specs()}
    if final_model_name not in specs:
        return DEFAULT_FEATURE_SET
    return specs[final_model_name].feature_set


def validate_feature_payload(features: dict[str, Any]) -> dict[str, float]:
    """Validate and normalize one input object with Otto features."""

    expected = set(EXPECTED_FEATURES)
    received = set(features)
    missing = sorted(expected - received, key=lambda name: int(name.split("_")[1]))
    extra = sorted(received - expected)

    if missing:
        preview = ", ".join(missing[:8])
        raise ValueError(f"Missing required features: {preview}")
    if extra:
        preview = ", ".join(extra[:8])
        raise ValueError(f"Unknown features in request: {preview}")

    normalized: dict[str, float] = {}
    for feature_name in EXPECTED_FEATURES:
        value = features[feature_name]
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{feature_name} must be numeric.") from exc
        if not np.isfinite(numeric_value):
            raise ValueError(f"{feature_name} must be finite.")
        if numeric_value < 0:
            raise ValueError(f"{feature_name} must be non-negative.")
        normalized[feature_name] = numeric_value
    return normalized


def payloads_to_frame(payloads: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert a list of payload dictionaries into an ordered DataFrame."""

    if not payloads:
        raise ValueError("Request must contain at least one item.")
    rows = [validate_feature_payload(features) for features in payloads]
    return pd.DataFrame(rows, columns=EXPECTED_FEATURES)


@lru_cache(maxsize=1)
def load_final_model(model_path: Path = MODEL_PATH) -> object:
    """Load the final model saved by src.experiments."""

    if not model_path.exists():
        raise FileNotFoundError(
            "Final model was not found. Run `python3 -m src.experiments` first."
        )
    return joblib.load(model_path)


def _predict_frame(frame: pd.DataFrame, top_k: int) -> list[dict[str, object]]:
    """Predict classes and probabilities for an already validated frame."""

    model = load_final_model()
    feature_set = get_final_feature_set()
    model_input = make_features(frame, list(EXPECTED_FEATURES), feature_set)
    probabilities = model.predict_proba(model_input)
    class_labels = list(model.classes_)

    results = []
    for row_probabilities in probabilities:
        probability_by_class = {
            label: float(probability)
            for label, probability in zip(class_labels, row_probabilities, strict=True)
        }
        probability_by_class = {
            label: probability_by_class.get(label, 0.0)
            for label in CLASS_LABELS
        }
        ranked = sorted(
            probability_by_class.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        results.append(
            {
                "predicted_class": ranked[0][0],
                "probabilities": probability_by_class,
                "top_classes": [
                    {"class_label": label, "probability": probability}
                    for label, probability in ranked[:top_k]
                ],
            }
        )
    return results


def predict_one(features: dict[str, Any], top_k: int = 3) -> dict[str, object]:
    """Predict one product category."""

    frame = payloads_to_frame([features])
    return _predict_frame(frame, top_k=top_k)[0]


def predict_many(payloads: list[dict[str, Any]], top_k: int = 3) -> list[dict[str, object]]:
    """Predict product categories for a batch of objects."""

    frame = payloads_to_frame(payloads)
    return _predict_frame(frame, top_k=top_k)
