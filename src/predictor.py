"""
Prediction and visualization of animal classification results.

Loads a trained model and displays images with their predicted class
and confidence score.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.image import load_img, img_to_array


def load_model_and_classes(
    model_path: Path,
    class_indices_path: Optional[Path] = None,
    data_path: Optional[Path] = None,
) -> Tuple[keras.Model, Dict[str, int], List[str]]:
    """
    Load trained model and class mapping.

    Args:
        model_path: Path to .keras model file.
        class_indices_path: Path to class_indices.json (saved during training).
        data_path: If class_indices_path is missing, infer from data directory.

    Returns:
        Tuple of (model, class_indices, class_names_sorted).
    """
    model = keras.models.load_model(model_path)

    if class_indices_path and class_indices_path.exists():
        with open(class_indices_path, encoding="utf-8") as f:
            class_indices = json.load(f)
    elif data_path and data_path.exists():
        subdirs = sorted([f.name for f in data_path.iterdir() if f.is_dir()])
        class_indices = {name: i for i, name in enumerate(subdirs)}
    else:
        raise FileNotFoundError(
            "Provide class_indices_path or data_path to resolve class names."
        )

    idx_to_name = {v: k for k, v in class_indices.items()}
    class_names = [idx_to_name[i] for i in sorted(idx_to_name)]
    return model, class_indices, class_names


def predict_image(
    model: keras.Model,
    image_path: Path,
    target_size: Tuple[int, int] = (224, 224),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predict class for a single image.

    Args:
        model: Trained Keras model.
        image_path: Path to image file.
        target_size: Input size (height, width).

    Returns:
        Tuple of (probabilities array, preprocessed image array).
    """
    img = load_img(image_path, target_size=target_size)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array / 255.0, axis=0)
    probs = model.predict(img_array, verbose=0)[0]
    return probs, img_array[0]


def visualize_predictions(
    model_path: Path,
    images_path: Path,
    output_path: Optional[Path] = None,
    class_indices_path: Optional[Path] = None,
    num_images: int = 12,
    target_size: Tuple[int, int] = (224, 224),
    fig_cols: int = 4,
) -> plt.Figure:
    """
    Load images from a directory, run predictions, and display results.

    Args:
        model_path: Path to trained .keras model.
        images_path: Directory with images, or path to single image.
        output_path: Where to save the visualization figure.
        class_indices_path: Path to class_indices.json.
        num_images: Maximum number of images to display.
        target_size: Input size for model.
        fig_cols: Number of columns in the grid.

    Returns:
        Matplotlib Figure.
    """
    images_path = Path(images_path)
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    data_path = None
    if images_path.is_dir():
        data_path = images_path
    else:
        for parent in images_path.parents:
            if (parent / "cat").exists() or (parent / "dog").exists():
                data_path = parent
                break

    model, class_indices, class_names = load_model_and_classes(
        model_path=model_path,
        class_indices_path=class_indices_path,
        data_path=data_path,
    )

    if images_path.is_file():
        image_files = [images_path]
    else:
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
        image_files = []
        for ext in exts:
            image_files.extend(images_path.rglob(f"*{ext}"))
        image_files = sorted(image_files)[:num_images]

    if not image_files:
        raise FileNotFoundError(f"No images found in {images_path}")

    num_images = min(len(image_files), num_images)
    image_files = image_files[:num_images]
    fig_rows = (num_images + fig_cols - 1) // fig_cols

    fig, axes = plt.subplots(fig_rows, fig_cols, figsize=(4 * fig_cols, 4 * fig_rows))
    if num_images == 1:
        axes = np.array([[axes]])
    elif fig_rows == 1:
        axes = axes.reshape(1, -1)

    for idx, img_path in enumerate(image_files):
        row, col = idx // fig_cols, idx % fig_cols
        ax = axes[row, col]

        probs, img_array = predict_image(model, img_path, target_size)
        pred_idx = int(np.argmax(probs))
        pred_class = class_names[pred_idx]
        confidence = float(probs[pred_idx])

        true_class = img_path.parent.name if img_path.parent != images_path else "?"
        ax.imshow(img_array)
        ax.set_title(
            f"Pred: {pred_class} ({confidence:.2f})\nTrue: {true_class}"
            if true_class != "?"
            else f"Pred: {pred_class} ({confidence:.2f})",
            fontsize=10,
        )
        ax.axis("off")

    for idx in range(len(image_files), fig_rows * fig_cols):
        row, col = idx // fig_cols, idx % fig_cols
        axes[row, col].axis("off")

    fig.suptitle(
        f"Animal Classification Results\nClasses: {', '.join(class_names)}",
        fontsize=12,
    )
    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Visualization saved to {output_path}")

    return fig


def predict_and_print(
    model_path: Path,
    images_path: Path,
    class_indices_path: Optional[Path] = None,
    data_path: Optional[Path] = None,
    target_size: Tuple[int, int] = (224, 224),
) -> List[Dict[str, Any]]:
    """
    Run predictions and print results in tabular form.

    Args:
        model_path: Path to trained model.
        images_path: Directory or single image path.
        class_indices_path: Path to class_indices.json.
        data_path: Data directory for class inference.
        target_size: Input size.

    Returns:
        List of dicts with image_path, predicted_class, confidence, top3.
    """
    model, class_indices, class_names = load_model_and_classes(
        model_path=model_path,
        class_indices_path=class_indices_path,
        data_path=data_path,
    )

    images_path = Path(images_path)
    if images_path.is_file():
        image_files = [images_path]
    else:
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
        image_files = []
        for ext in exts:
            image_files.extend(images_path.rglob(f"*{ext}"))
        image_files = sorted(image_files)

    results = []
    print(f"\nClasses: {', '.join(class_names)}\n")
    print(f"{'Image':<40} {'Predicted':<15} {'Confidence':<10} {'Top 3'}")
    print("-" * 90)

    for img_path in image_files:
        probs, _ = predict_image(model, img_path, target_size)
        pred_idx = int(np.argmax(probs))
        pred_class = class_names[pred_idx]
        confidence = float(probs[pred_idx])

        top3_idx = np.argsort(probs)[::-1][:3]
        top3_str = ", ".join(
            f"{class_names[i]}({probs[i]:.2f})" for i in top3_idx
        )

        true_class = img_path.parent.name if img_path.parent.name in class_names else ""
        results.append({
            "image_path": str(img_path),
            "predicted_class": pred_class,
            "confidence": confidence,
            "true_class": true_class,
            "top3": [(class_names[i], float(probs[i])) for i in top3_idx],
        })

        short_name = img_path.name[:37] + ".." if len(img_path.name) > 40 else img_path.name
        print(f"{short_name:<40} {pred_class:<15} {confidence:<10.2f} {top3_str}")

    return results
