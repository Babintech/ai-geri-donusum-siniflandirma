"""Download the deduplicated Smart Bin Waste dataset from Kaggle.

Usage:
    pip install kagglehub
    python scripts/download_dataset.py [--output dataset]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

DATASET_SLUG = "efecankara/smart-bin-waste-classification"


def download_dataset(output_dir: Path) -> Path:
    """Download the curated Kaggle dataset and sync images + metadata."""
    try:
        import kagglehub
    except ImportError:
        url = f"https://www.kaggle.com/datasets/{DATASET_SLUG}"
        print(
            "kagglehub is not installed. Run `pip install kagglehub` "
            f"or download manually from {url}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    cached_path = Path(kagglehub.dataset_download(DATASET_SLUG))
    output_dir.mkdir(parents=True, exist_ok=True)

    meta_candidates = sorted(cached_path.rglob("metadata.csv"))
    if meta_candidates:
        shutil.copy2(meta_candidates[0], output_dir / "metadata.csv")

    cardboard_dirs = [p for p in cached_path.rglob("cardboard") if p.is_dir()]
    if not cardboard_dirs:
        raise FileNotFoundError(
            f"Expected class folders under downloaded cache: {cached_path}"
        )

    img_root = cardboard_dirs[0].parent
    for class_dir in sorted(img_root.iterdir()):
        if not class_dir.is_dir():
            continue
        target_class_dir = output_dir / class_dir.name
        shutil.copytree(class_dir, target_class_dir, dirs_exist_ok=True)

    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the deduplicated Smart Bin Waste dataset."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset"),
        help="Local destination directory (default: dataset/).",
    )
    args = parser.parse_args()
    dest = download_dataset(args.output)
    print(f"Dataset ready at: {dest.resolve()}")


if __name__ == "__main__":
    main()
