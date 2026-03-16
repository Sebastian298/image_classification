"""
Transfer learning with pre-trained models for animal image classification.

Uses tf.keras.applications (VGG16, MobileNetV2, ResNet50) with frozen base
and custom classifier head. Option to unfreeze last layers for fine-tuning.
"""

from typing import Optional, Tuple

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2, ResNet50, VGG16


def build_vgg16(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    dropout_rate: float = 0.5,
    fine_tune_layers: Optional[int] = None,
) -> keras.Model:
    """
    Build VGG16-based transfer learning model.

    Args:
        input_shape: (height, width, channels). Use (224, 224, 3).
        num_classes: Number of output classes.
        dropout_rate: Dropout rate before classifier.
        fine_tune_layers: Number of top layers to unfreeze (None = all frozen).

    Returns:
        Compiled Keras model.
    """
    base = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base.trainable = fine_tune_layers is None or fine_tune_layers == 0
    if fine_tune_layers and fine_tune_layers > 0:
        for layer in base.layers[-fine_tune_layers:]:
            layer.trainable = True

    inputs = keras.Input(shape=input_shape)
    x = base(inputs, training=base.trainable)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="vgg16_transfer")


def build_mobilenet(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    dropout_rate: float = 0.5,
    fine_tune_layers: Optional[int] = None,
) -> keras.Model:
    """
    Build MobileNetV2-based transfer learning model.

    Args:
        input_shape: (height, width, channels). Use (224, 224, 3).
        num_classes: Number of output classes.
        dropout_rate: Dropout rate before classifier.
        fine_tune_layers: Number of top layers to unfreeze (None = all frozen).

    Returns:
        Compiled Keras model.
    """
    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base.trainable = fine_tune_layers is None or fine_tune_layers == 0
    if fine_tune_layers and fine_tune_layers > 0:
        for layer in base.layers[-fine_tune_layers:]:
            layer.trainable = True

    inputs = keras.Input(shape=input_shape)
    x = base(inputs, training=base.trainable)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="mobilenet_transfer")


def build_resnet50(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    dropout_rate: float = 0.5,
    fine_tune_layers: Optional[int] = None,
) -> keras.Model:
    """
    Build ResNet50-based transfer learning model.

    Args:
        input_shape: (height, width, channels). Use (224, 224, 3).
        num_classes: Number of output classes.
        dropout_rate: Dropout rate before classifier.
        fine_tune_layers: Number of top layers to unfreeze (None = all frozen).

    Returns:
        Compiled Keras model.
    """
    base = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base.trainable = fine_tune_layers is None or fine_tune_layers == 0
    if fine_tune_layers and fine_tune_layers > 0:
        for layer in base.layers[-fine_tune_layers:]:
            layer.trainable = True

    inputs = keras.Input(shape=input_shape)
    x = base(inputs, training=base.trainable)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="resnet50_transfer")
