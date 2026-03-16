"""
Download and organize the Animals-10 dataset for image classification.

Uses opendatasets to fetch from Kaggle. Requires Kaggle API credentials
in ~/.kaggle/kaggle.json or %USERPROFILE%\.kaggle\kaggle.json.
"""

import shutil
from pathlib import Path
from typing import Optional

# Italian to English class name mapping for Animals-10
CLASS_MAPPING = {
    "cane": "dog",
    "cavallo": "horse",
    "elefante": "elephant",
    "farfalla": "butterfly",
    "gallina": "chicken",
    "gatto": "cat",
    "mucca": "cow",
    "pecora": "sheep",
    "ragno": "spider",
    "scoiattolo": "squirrel",
}


def download_animals10(output_dir: Path) -> Path:
    """
    Download Animals-10 dataset from Kaggle and organize for flow_from_directory.

    Args:
        output_dir: Base directory for the dataset (e.g., data/animales).

    Returns:
        Path to the organized dataset directory.
    """
    try:
        import opendatasets as od
    except ImportError as e:
        raise ImportError(
            "opendatasets is required. Install with: pip install opendatasets"
        ) from e

    kaggle_url = "https://www.kaggle.com/datasets/alessiocorrado99/animals10"
    download_path = output_dir.parent / "animals10_kaggle"
    download_path.mkdir(parents=True, exist_ok=True)

    od.download(kaggle_url, str(download_path))

    raw_img: Optional[Path] = None
    for candidate in [
        download_path / "animals10" / "raw-img",
        download_path / "animals-10" / "raw-img",
    ]:
        if candidate.exists():
            raw_img = candidate
            break

    if raw_img is None:
        dataset_dir = download_path / "animals10"
        if not dataset_dir.exists():
            dataset_dir = download_path / "animals-10"
        if dataset_dir.exists():
            for child in dataset_dir.iterdir():
                if child.is_dir() and "raw" in child.name.lower():
                    raw_img = child
                    break

    if raw_img is None or not raw_img.exists():
        raise FileNotFoundError(
            f"Expected raw-img folder not found in {download_path}. "
            "Check the dataset structure."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    for src_class_dir in raw_img.iterdir():
        if not src_class_dir.is_dir():
            continue
        class_name = src_class_dir.name.lower()
        target_name = CLASS_MAPPING.get(class_name, class_name)
        target_dir = output_dir / target_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for img_file in src_class_dir.iterdir():
            if img_file.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".gif"):
                shutil.copy2(img_file, target_dir / img_file.name)

    shutil.rmtree(download_path, ignore_errors=True)
    return output_dir


def ensure_dataset(
    base_path: Optional[Path] = None,
    download_if_missing: bool = True,
) -> Path:
    """
    Ensure the dataset exists at the expected location.

    Args:
        base_path: Base path for data (default: project_root/data).
        download_if_missing: If True, download when dataset is missing.

    Returns:
        Path to data/animales directory.
    """
    if base_path is None:
        base_path = Path(__file__).resolve().parents[2] / "data"
    output_dir = base_path / "animales"

    if output_dir.exists() and any(output_dir.iterdir()):
        return output_dir

    if download_if_missing:
        return download_animals10(output_dir)

    raise FileNotFoundError(
        f"Dataset not found at {output_dir}. Run: python scripts/download_data.py"
    )
