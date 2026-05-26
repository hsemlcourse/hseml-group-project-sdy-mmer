"""Interpretability utilities for the final CP3 report."""

from __future__ import annotations

import argparse
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.baseline import make_train_val_test_split
from src.config import MODELS_DIR, RANDOM_STATE, REPORT_IMAGES_DIR, TARGET_COLUMN
from src.data import get_feature_columns, load_raw_data, validate_otto_data
from src.experiments import make_features
from src.prediction import get_final_feature_set


def build_feature_importance_plot(
    seed: int = RANDOM_STATE,
    sample_size: int = 500,
    n_repeats: int = 2,
) -> pd.DataFrame:
    """Compute permutation importance and save a top-feature plot."""

    REPORT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "final_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            "Final model was not found. Run `python3 -m src.experiments` first."
        )

    data = load_raw_data()
    validate_otto_data(data)
    feature_columns = get_feature_columns(data.train)
    _, _, holdout_part = make_train_val_test_split(data.train, seed=seed)
    if len(holdout_part) > sample_size:
        holdout_part = holdout_part.sample(n=sample_size, random_state=seed)

    feature_set = get_final_feature_set()
    features = make_features(holdout_part, feature_columns, feature_set)
    target = holdout_part[TARGET_COLUMN]
    model = joblib.load(model_path)

    random_generator = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        base_probabilities = model.predict_proba(features)
    base_loss = log_loss(target, base_probabilities, labels=model.classes_)

    rows = []
    for feature_name in features.columns:
        losses = []
        for _ in range(n_repeats):
            shuffled = features.copy()
            shuffled[feature_name] = random_generator.permutation(shuffled[feature_name].to_numpy())
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                probabilities = model.predict_proba(shuffled)
            losses.append(log_loss(target, probabilities, labels=model.classes_))

        loss_deltas = np.array(losses) - base_loss
        rows.append(
            {
                "feature": feature_name,
                "importance_mean": float(loss_deltas.mean()),
                "importance_std": float(loss_deltas.std()),
            }
        )

    importance_frame = pd.DataFrame(rows).sort_values("importance_mean", ascending=False)

    top_features = importance_frame.head(15)
    plt.figure(figsize=(9, 6))
    plt.barh(top_features["feature"][::-1], top_features["importance_mean"][::-1])
    plt.title("Top-15 permutation importance features")
    plt.xlabel("Mean decrease in neg_log_loss")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(REPORT_IMAGES_DIR / "feature_importance.png", dpi=160)
    plt.close()

    return importance_frame


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--n-repeats", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""

    args = parse_args()
    result = build_feature_importance_plot(
        seed=args.seed,
        sample_size=args.sample_size,
        n_repeats=args.n_repeats,
    )
    print(result.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
