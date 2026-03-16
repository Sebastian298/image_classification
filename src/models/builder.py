"""
Model builder factory for creating models by name.
"""

from typing import Any, Dict, Optional, Tuple

from tensorflow import keras

from src.models import cnn, transfer_learning

MODEL_REGISTRY: Dict[str, Any] = {
    "custom_cnn": cnn.build_cnn_shallow,
    "custom_cnn_shallow": cnn.build_cnn_shallow,
    "custom_cnn_medium": cnn.build_cnn_medium,
    "custom_cnn_deep": cnn.build_cnn_deep,
    "vgg16": transfer_learning.build_vgg16,
    "mobilenet": transfer_learning.build_mobilenet,
    "resnet50": transfer_learning.build_resnet50,
}


def build_model(
    model_name: str,
    input_shape: Tuple[int, int, int],
    num_classes: int,
    dropout_rate: float = 0.5,
    fine_tune_layers: Optional[int] = None,
    **kwargs: Any,
) -> keras.Model:
    """
    Build a model by name.

    Args:
        model_name: One of custom_cnn, custom_cnn_medium, custom_cnn_deep,
            vgg16, mobilenet, resnet50.
        input_shape: (height, width, channels).
        num_classes: Number of output classes.
        dropout_rate: Dropout rate for classifier.
        fine_tune_layers: For transfer learning, number of layers to unfreeze.
        **kwargs: Additional model-specific arguments.

    Returns:
        Uncompiled Keras model.

    Raises:
        ValueError: If model_name is not recognized.
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}"
        )

    builder = MODEL_REGISTRY[model_name]

    if model_name in ("vgg16", "mobilenet", "resnet50"):
        return builder(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            fine_tune_layers=fine_tune_layers,
            **kwargs,
        )

    return builder(
        input_shape=input_shape,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        **kwargs,
    )
