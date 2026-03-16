"""
Confusion matrix computation and visualization.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix as sklearn_confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[list] = None,
) -> np.ndarray:
    """
    Compute confusion matrix from true and predicted labels.

    Args:
        y_true: True class indices (1D).
        y_pred: Predicted class indices (1D).
        class_names: Optional list of class names for display.

    Returns:
        Confusion matrix as 2D numpy array.
    """
    return sklearn_confusion_matrix(y_true, y_pred)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[list] = None,
    output_path: Optional[Path] = None,
    figsize: tuple = (10, 8),
) -> plt.Figure:
    """
    Plot and optionally save confusion matrix.

    Args:
        y_true: True class indices (1D).
        y_pred: Predicted class indices (1D).
        class_names: Optional list of class names for axis labels.
        output_path: Path to save the figure.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    cm = compute_confusion_matrix(y_true, y_pred, class_names)

    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def get_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[list] = None,
) -> Dict[str, Any]:
    """
    Compute per-class and overall metrics (precision, recall, F1).

    Args:
        y_true: True class indices (1D).
        y_pred: Predicted class indices (1D).
        class_names: Optional list of class names for report.

    Returns:
        Dict with confusion_matrix, precision, recall, f1, classification_report.
    """
    cm = compute_confusion_matrix(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )

    return {
        "confusion_matrix": cm,
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "classification_report": report,
    }


def evaluate_model_predictions(
    model: Any,
    generator: Any,
    steps: Optional[int] = None,
    class_indices: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Get predictions from a generator and compute confusion matrix and metrics.

    Args:
        model: Trained Keras model.
        generator: Data generator (e.g., validation generator).
        steps: Number of batches to evaluate (default: len(generator)).
        class_indices: Mapping from class name to index (from flow_from_directory).

    Returns:
        Dict with y_true, y_pred, metrics, and class_names.
    """
    steps = steps or len(generator)
    y_true_list: list = []
    y_pred_list: list = []

    for _ in range(steps):
        x_batch, y_batch = next(iter(generator))
        preds = model.predict(x_batch, verbose=0)
        y_true_list.extend(np.argmax(y_batch, axis=1))
        y_pred_list.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)

    if class_indices:
        idx_to_name = {v: k for k, v in class_indices.items()}
        class_names = [idx_to_name[i] for i in sorted(idx_to_name)]
    else:
        class_names = None

    metrics = get_classification_metrics(y_true, y_pred, class_names)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "metrics": metrics,
        "class_names": class_names,
    }
