"""
Custom CNN architectures for animal image classification.

Implements shallow, medium, and deep variants with Conv2D, BatchNorm,
ReLU, MaxPool, and Dropout.
"""

from typing import Tuple

from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_shallow(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    dropout_rate: float = 0.5,
) -> keras.Model:
    """
    Build a shallow custom CNN (2 conv blocks).

    Args:
        input_shape: (height, width, channels).
        num_classes: Number of output classes.
        dropout_rate: Dropout rate before classifier.

    Returns:
        Compiled Keras model.
    """
    inputs = keras.Input(shape=input_shape)

    x = layers.Conv2D(32, (3, 3), padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="custom_cnn_shallow")


def build_cnn_medium(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    dropout_rate: float = 0.5,
) -> keras.Model:
    """
    Build a medium custom CNN (4 conv blocks).

    Args:
        input_shape: (height, width, channels).
        num_classes: Number of output classes.
        dropout_rate: Dropout rate before classifier.

    Returns:
        Compiled Keras model.
    """
    inputs = keras.Input(shape=input_shape)
    x = inputs

    for i, filters in enumerate([32, 64, 128, 128]):
        x = layers.Conv2D(filters, (3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="custom_cnn_medium")


def build_cnn_deep(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    dropout_rate: float = 0.5,
) -> keras.Model:
    """
    Build a deep custom CNN (6 conv blocks).

    Args:
        input_shape: (height, width, channels).
        num_classes: Number of output classes.
        dropout_rate: Dropout rate before classifier.

    Returns:
        Compiled Keras model.
    """
    inputs = keras.Input(shape=input_shape)
    x = inputs

    for filters in [32, 64, 128, 256, 256, 256]:
        x = layers.Conv2D(filters, (3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, (3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="custom_cnn_deep")
