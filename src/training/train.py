"""
Training pipeline for animal image classification.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from tensorflow import keras

from src.data.generators import crear_generadores_datos
from src.evaluation.confusion_matrix import (
    evaluate_model_predictions,
    plot_confusion_matrix,
)
from src.models.builder import build_model


def train_model(
    data_path: str | Path,
    model_name: str = "custom_cnn",
    target_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.5,
    fine_tune_layers: Optional[int] = None,
    output_dir: Optional[Path] = None,
    early_stopping_patience: int = 5,
    save_best_only: bool = True,
) -> Tuple[keras.Model, keras.callbacks.History, Dict[str, Any]]:
    """
    Train a model on the animal dataset.

    Args:
        data_path: Path to data/animales directory.
        model_name: Model to use (custom_cnn, mobilenet, vgg16, etc.).
        target_size: Image size (height, width).
        batch_size: Batch size.
        epochs: Number of epochs.
        learning_rate: Learning rate.
        dropout_rate: Dropout rate.
        fine_tune_layers: For transfer learning, layers to unfreeze.
        output_dir: Directory for checkpoints and outputs.
        early_stopping_patience: Patience for early stopping.
        save_best_only: Save only best checkpoint.

    Returns:
        Tuple of (trained_model, history, class_indices).
    """
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data path not found: {data_path}")

    train_gen, val_gen, class_indices = crear_generadores_datos(
        ruta_base=data_path,
        objetivo=target_size,
        batch_size=batch_size,
    )

    num_classes = len(class_indices)
    input_shape = (target_size[0], target_size[1], 3)

    model = build_model(
        model_name=model_name,
        input_shape=input_shape,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        fine_tune_layers=fine_tune_layers,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks: list = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_patience,
            restore_best_weights=True,
        ),
    ]

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=str(output_dir / "best_model.keras"),
                monitor="val_accuracy",
                save_best_only=save_best_only,
                verbose=1,
            )
        )
        with open(output_dir / "class_indices.json", "w", encoding="utf-8") as f:
            json.dump(class_indices, f, indent=2)

    history = model.fit(
        train_gen,
        steps_per_epoch=len(train_gen),
        epochs=epochs,
        validation_data=val_gen,
        validation_steps=len(val_gen),
        callbacks=callbacks,
        verbose=1,
    )

    return model, history, class_indices


def train_and_evaluate(
    data_path: str | Path,
    model_name: str = "custom_cnn",
    output_dir: Optional[Path] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Train a model and compute confusion matrix and metrics.

    Args:
        data_path: Path to data/animales.
        model_name: Model name.
        output_dir: Output directory for model and plots.
        **kwargs: Additional arguments for train_model.

    Returns:
        Dict with model, history, metrics, class_indices.
    """
    output_dir = Path(output_dir) if output_dir else Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    model, history, class_indices = train_model(
        data_path=data_path,
        model_name=model_name,
        output_dir=output_dir,
        **kwargs,
    )

    train_gen, val_gen, _ = crear_generadores_datos(
        ruta_base=data_path,
        objetivo=kwargs.get("target_size", (224, 224)),
        batch_size=kwargs.get("batch_size", 32),
    )

    eval_result = evaluate_model_predictions(
        model=model,
        generator=val_gen,
        steps=len(val_gen),
        class_indices=class_indices,
    )

    plot_confusion_matrix(
        y_true=eval_result["y_true"],
        y_pred=eval_result["y_pred"],
        class_names=eval_result["class_names"],
        output_path=output_dir / "confusion_matrix.png",
    )

    return {
        "model": model,
        "history": history,
        "class_indices": class_indices,
        "metrics": eval_result["metrics"],
        "eval_result": eval_result,
    }
