"""
CLI script to download the Animals-10 dataset.

Requires Kaggle API credentials. Run from project root:
    python scripts/download_data.py
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.data.download_dataset import download_animals10


def main() -> None:
    """Download and organize the Animals-10 dataset."""
    parser = argparse.ArgumentParser(description="Download Animals-10 dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "data" / "animales",
        help="Output directory for organized dataset",
    )
    args = parser.parse_args()

    print("Downloading Animals-10 dataset from Kaggle...")
    print("Ensure you have Kaggle API credentials in ~/.kaggle/kaggle.json")
    try:
        output_dir = download_animals10(args.output)
        print(f"Dataset ready at: {output_dir}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
