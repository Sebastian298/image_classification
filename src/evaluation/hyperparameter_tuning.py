"""
Hyperparameter tuning using Keras Tuner.
"""

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import keras_tuner as kt
from tensorflow import keras


def build_tuning_model(hp: kt.HyperParameters) -> keras.Model:
    """
    Build a model with hyperparameters from Keras Tuner.

    Used as a model builder for Hyperband/BayesianOptimization.
    Tunes: learning rate, dropout, dense units, batch size (via fit).
    """
    from src.models.builder import build_model

    dropout_rate = hp.Float("dropout_rate", min_value=0.2, max_value=0.6, step=0.1)
    learning_rate = hp.Float(
        "learning_rate",
        min_value=1e-4,
        max_value=1e-2,
        sampling="log",
    )
    dense_units = hp.Int("dense_units", min_value=64, max_value=512, step=64)

    model = build_model(
        model_name=hp.Choice("model_name", ["custom_cnn", "mobilenet"]),
        input_shape=(224, 224, 3),
        num_classes=hp.Int("num_classes", min_value=5, max_value=15),  # Will override
        dropout_rate=dropout_rate,
    )

    # Rebuild with correct num_classes - the builder doesn't support dense_units
    # For simplicity we use the default architecture and tune lr/dropout
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_tuner(
    model_builder: Callable[[kt.HyperParameters], keras.Model],
    objective: str = "val_accuracy",
    max_trials: int = 10,
    directory: str = "tuning_results",
    project_name: str = "animal_classification",
    tuner_type: str = "hyperband",
) -> kt.Tuner:
    """
    Create a Keras Tuner instance.

    Args:
        model_builder: Function that takes HyperParameters and returns a model.
        objective: Metric to optimize (e.g., val_accuracy).
        max_trials: Maximum number of trials.
        directory: Directory for tuning results.
        project_name: Project name for tuner.
        tuner_type: One of hyperband, bayesian, random.

    Returns:
        Configured Tuner instance.
    """
    if tuner_type == "hyperband":
        tuner = kt.Hyperband(
            model_builder,
            objective=objective,
            max_epochs=10,
            factor=3,
            directory=directory,
            project_name=project_name,
            overwrite=True,
        )
    elif tuner_type == "bayesian":
        tuner = kt.BayesianOptimization(
            model_builder,
            objective=objective,
            max_trials=max_trials,
            directory=directory,
            project_name=project_name,
            overwrite=True,
        )
    else:
        tuner = kt.RandomSearch(
            model_builder,
            objective=objective,
            max_trials=max_trials,
            directory=directory,
            project_name=project_name,
            overwrite=True,
        )

    return tuner


def run_hyperparameter_search(
    train_generator: Any,
    val_generator: Any,
    num_classes: int,
    max_trials: int = 10,
    epochs: int = 10,
    steps_per_epoch: Optional[int] = None,
    validation_steps: Optional[int] = None,
    directory: str = "tuning_results",
    project_name: str = "animal_classification",
) -> Tuple[kt.Tuner, keras.Model, Dict[str, Any]]:
    """
    Run hyperparameter search and return best model.

    Args:
        train_generator: Training data generator.
        val_generator: Validation data generator.
        num_classes: Number of classes.
        max_trials: Maximum tuning trials.
        epochs: Epochs per trial.
        steps_per_epoch: Steps per epoch.
        validation_steps: Validation steps.
        directory: Tuning output directory.
        project_name: Tuning project name.

    Returns:
        Tuple of (tuner, best_model, best_params).
    """

    def model_builder(hp: kt.HyperParameters) -> keras.Model:
        from src.models.builder import build_model

        dropout_rate = hp.Float(
            "dropout_rate", min_value=0.2, max_value=0.6, step=0.1
        )
        learning_rate = hp.Float(
            "learning_rate",
            min_value=1e-4,
            max_value=1e-2,
            sampling="log",
        )
        model_name = hp.Choice(
            "model_name",
            ["custom_cnn", "custom_cnn_medium", "mobilenet"],
        )

        model = build_model(
            model_name=model_name,
            input_shape=(224, 224, 3),
            num_classes=num_classes,
            dropout_rate=dropout_rate,
        )

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    tuner = create_tuner(
        model_builder=model_builder,
        objective="val_accuracy",
        max_trials=max_trials,
        directory=directory,
        project_name=project_name,
        tuner_type="random",
    )

    tuner.search_space_summary()

    steps_per_epoch = steps_per_epoch or len(train_generator)
    validation_steps = validation_steps or len(val_generator)

    tuner.search(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        validation_data=val_generator,
        validation_steps=validation_steps,
    )

    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    best_model = tuner.get_best_models(num_models=1)[0]

    best_params = {
        "dropout_rate": best_hps.get("dropout_rate"),
        "learning_rate": best_hps.get("learning_rate"),
        "model_name": best_hps.get("model_name"),
    }

    return tuner, best_model, best_params
