"""Generate first-pass EDA figures for the project report."""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORT_IMAGES_DIR, TARGET_COLUMN
from src.data import build_dataset_summary, get_feature_columns, load_raw_data, validate_otto_data


def get_plotting_libraries():
    """Configure matplotlib for headless runs and return plotting modules."""

    matplotlib_dir = PROCESSED_DATA_DIR / "matplotlib"
    cache_dir = PROCESSED_DATA_DIR / "cache"
    matplotlib_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    return plt, sns


def save_class_distribution(train: pd.DataFrame) -> None:
    """Save target class distribution bar chart."""

    plt, sns = get_plotting_libraries()
    class_counts = train[TARGET_COLUMN].value_counts().sort_index()
    plt.figure(figsize=(9, 5))
    sns.barplot(x=class_counts.index, y=class_counts.values, color="#3B82F6")
    plt.title("Target class distribution")
    plt.xlabel("Class")
    plt.ylabel("Rows")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(REPORT_IMAGES_DIR / "class_distribution.png", dpi=160)
    plt.close()


def save_zero_share_plot(train: pd.DataFrame, feature_columns: list[str]) -> None:
    """Save histogram of zero shares across features."""

    plt, sns = get_plotting_libraries()
    zero_share = (train[feature_columns] == 0).mean().sort_values()
    plt.figure(figsize=(9, 5))
    sns.histplot(zero_share, bins=20, color="#10B981")
    plt.title("Share of zero values by feature")
    plt.xlabel("Zero share")
    plt.ylabel("Feature count")
    plt.tight_layout()
    plt.savefig(REPORT_IMAGES_DIR / "feature_zero_share_hist.png", dpi=160)
    plt.close()


def save_class_feature_heatmap(train: pd.DataFrame, feature_columns: list[str]) -> None:
    """Save class-wise mean values for the most variable features."""

    plt, sns = get_plotting_libraries()
    top_features = train[feature_columns].var().sort_values(ascending=False).head(20).index
    class_feature_means = train.groupby(TARGET_COLUMN)[top_features].mean()

    plt.figure(figsize=(12, 6))
    sns.heatmap(class_feature_means, cmap="viridis")
    plt.title("Mean feature values by class: top 20 variable features")
    plt.xlabel("Feature")
    plt.ylabel("Class")
    plt.tight_layout()
    plt.savefig(REPORT_IMAGES_DIR / "class_feature_means_heatmap.png", dpi=160)
    plt.close()


def run_eda() -> dict[str, object]:
    """Validate data, save summary JSON, and generate figures."""

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    data = load_raw_data()
    validate_otto_data(data)
    feature_columns = get_feature_columns(data.train)

    save_class_distribution(data.train)
    save_zero_share_plot(data.train, feature_columns)
    save_class_feature_heatmap(data.train, feature_columns)

    summary = build_dataset_summary(data)
    with (PROCESSED_DATA_DIR / "dataset_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    return argparse.ArgumentParser(description=__doc__).parse_args()


def main() -> None:
    """CLI entry point."""

    parse_args()
    summary = run_eda()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
