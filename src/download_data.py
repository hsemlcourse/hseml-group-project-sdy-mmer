"""Download and unpack the Otto Kaggle dataset.

This script documents a reproducible data acquisition path. It expects Kaggle
credentials to be configured before running:
https://github.com/Kaggle/kaggle-api
"""

from __future__ import annotations

import argparse
import subprocess
import zipfile
from pathlib import Path

from src.config import RAW_DATA_DIR

COMPETITION = "otto-group-product-classification-challenge"
EXPECTED_FILES = ("train.csv", "test.csv", "sampleSubmission.csv")


def run_command(command: list[str]) -> None:
    """Run a command and raise an informative error on failure."""

    subprocess.run(command, check=True)


def unpack_archive(archive_path: Path, output_dir: Path = RAW_DATA_DIR) -> None:
    """Unpack Kaggle competition archive into data/raw."""

    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(output_dir)


def validate_downloaded_files(raw_dir: Path = RAW_DATA_DIR) -> list[Path]:
    """Return expected raw file paths, failing if any file is missing."""

    missing = [file_name for file_name in EXPECTED_FILES if not (raw_dir / file_name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing downloaded files: {missing}")
    return [raw_dir / file_name for file_name in EXPECTED_FILES]


def download_dataset(raw_dir: Path = RAW_DATA_DIR) -> list[Path]:
    """Download, unpack, and validate the Kaggle dataset."""

    raw_dir.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            "kaggle",
            "competitions",
            "download",
            COMPETITION,
            "-p",
            str(raw_dir),
        ]
    )
    archive_path = raw_dir / f"{COMPETITION}.zip"
    unpack_archive(archive_path, raw_dir)
    return validate_downloaded_files(raw_dir)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Directory where the Kaggle archive and CSV files are stored.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""

    args = parse_args()
    files = download_dataset(args.raw_dir)
    for file_path in files:
        print(file_path)


if __name__ == "__main__":
    main()
