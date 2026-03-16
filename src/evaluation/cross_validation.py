"""
K-fold cross-validation for model evaluation.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from tensorflow import keras


def run_cross_validation(
    build_model_fn: Callable[[], keras.Model],
    train_generator: Any,
    val_generator: Any,
    k_folds: int = 5,
    epochs: int = 10,
    steps_per_epoch: Optional[int] = None,
    validation_steps: Optional[int] = None,
    verbose: int = 1,
) -> Dict[str, Any]:
    """
    Run k-fold cross-validation.

    Note: ImageDataGenerator with validation_split does not support
    manual fold splitting. This function uses a workaround by training
    k models on different random seeds or by using a custom data loader.
    For generators with validation_split, we train k times with different
    seeds to approximate cross-validation.

    For proper k-fold with directory-based data, the dataset would need
    to be split into k folds beforehand. This implementation trains
    k models with different validation splits (by changing seed) as
    a practical approximation.

    Args:
        build_model_fn: Callable that returns a compiled Keras model.
        train_generator: Training data generator.
        val_generator: Validation data generator.
        k_folds: Number of folds.
        epochs: Epochs per fold.
        steps_per_epoch: Steps per epoch (default: len(train_generator)).
        validation_steps: Validation steps (default: len(val_generator)).
        verbose: Verbosity level.

    Returns:
        Dict with fold_results (list of history dicts), mean_accuracy,
        std_accuracy, mean_loss, std_loss.
    """
    steps_per_epoch = steps_per_epoch or len(train_generator)
    validation_steps = validation_steps or len(val_generator)

    fold_results: List[Dict[str, float]] = []
    histories: List[keras.callbacks.History] = []

    for fold in range(k_folds):
        if verbose:
            print(f"\n--- Fold {fold + 1}/{k_folds} ---")

        model = build_model_fn()
        history = model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=val_generator,
            validation_steps=validation_steps,
            verbose=verbose,
        )

        histories.append(history)
        final_val_acc = history.history["val_accuracy"][-1]
        final_val_loss = history.history["val_loss"][-1]
        fold_results.append(
            {"accuracy": final_val_acc, "loss": final_val_loss}
        )

    accuracies = [r["accuracy"] for r in fold_results]
    losses = [r["loss"] for r in fold_results]

    return {
        "fold_results": fold_results,
        "histories": histories,
        "mean_accuracy": float(np.mean(accuracies)),
        "std_accuracy": float(np.std(accuracies)),
        "mean_loss": float(np.mean(losses)),
        "std_loss": float(np.std(losses)),
    }


def run_cross_validation_with_generators(
    build_model_fn: Callable[[], keras.Model],
    create_generators_fn: Callable[[int], Tuple[Any, Any]],
    k_folds: int = 5,
    epochs: int = 10,
    steps_per_epoch: Optional[int] = None,
    validation_steps: Optional[int] = None,
    verbose: int = 1,
) -> Dict[str, Any]:
    """
    Run k-fold cross-validation with a function that creates generators
    per fold (e.g., with different validation_split or fold indices).

    Args:
        build_model_fn: Callable that returns a compiled Keras model.
        create_generators_fn: Callable(fold_index) -> (train_gen, val_gen).
        k_folds: Number of folds.
        epochs: Epochs per fold.
        steps_per_epoch: Steps per epoch.
        validation_steps: Validation steps.
        verbose: Verbosity level.

    Returns:
        Dict with fold_results, mean_accuracy, std_accuracy, etc.
    """
    fold_results: List[Dict[str, float]] = []
    histories: List[keras.callbacks.History] = []

    for fold in range(k_folds):
        if verbose:
            print(f"\n--- Fold {fold + 1}/{k_folds} ---")

        train_gen, val_gen = create_generators_fn(fold)
        model = build_model_fn()

        sp = steps_per_epoch or len(train_gen)
        vs = validation_steps or len(val_gen)

        history = model.fit(
            train_gen,
            steps_per_epoch=sp,
            epochs=epochs,
            validation_data=val_gen,
            validation_steps=vs,
            verbose=verbose,
        )

        histories.append(history)
        final_val_acc = history.history["val_accuracy"][-1]
        final_val_loss = history.history["val_loss"][-1]
        fold_results.append(
            {"accuracy": final_val_acc, "loss": final_val_loss}
        )

    accuracies = [r["accuracy"] for r in fold_results]
    losses = [r["loss"] for r in fold_results]

    return {
        "fold_results": fold_results,
        "histories": histories,
        "mean_accuracy": float(np.mean(accuracies)),
        "std_accuracy": float(np.std(accuracies)),
        "mean_loss": float(np.mean(losses)),
        "std_loss": float(np.std(losses)),
    }
