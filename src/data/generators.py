"""
Data generators for training and validation with augmentation.

Extends the base assignment code with configurable augmentation
and class index mapping for evaluation.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from tensorflow.keras.preprocessing.image import ImageDataGenerator


def crear_generadores_datos(
    ruta_base: str | Path,
    objetivo: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    validation_split: float = 0.2,
    rotation_range: int = 20,
    width_shift_range: float = 0.2,
    height_shift_range: float = 0.2,
    horizontal_flip: bool = True,
    vertical_flip: bool = False,
    zoom_range: float = 0.2,
    shear_range: float = 0.2,
    brightness_range: Optional[Tuple[float, float]] = (0.8, 1.2),
    seed: int = 42,
) -> Tuple[Any, Any, Dict[str, int]]:
    """
    Create data generators for training and validation with augmentation.

    Args:
        ruta_base: Base directory with class subdirectories (one folder per class).
        objetivo: Target image size (height, width).
        batch_size: Batch size for generators.
        validation_split: Fraction of data for validation (0.0 to 1.0).
        rotation_range: Degree range for random rotations.
        width_shift_range: Fraction for horizontal shift.
        height_shift_range: Fraction for vertical shift.
        horizontal_flip: Whether to apply random horizontal flips.
        vertical_flip: Whether to apply random vertical flips.
        zoom_range: Fraction for random zoom.
        shear_range: Shear intensity.
        brightness_range: Range for brightness adjustment.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_generator, validation_generator, class_indices).
        class_indices maps class name to integer index.
    """
    ruta_base = Path(ruta_base)
    if not ruta_base.exists():
        raise FileNotFoundError(f"Base path does not exist: {ruta_base}")

    datagen_entrenamiento = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=rotation_range,
        width_shift_range=width_shift_range,
        height_shift_range=height_shift_range,
        horizontal_flip=horizontal_flip,
        vertical_flip=vertical_flip,
        zoom_range=zoom_range,
        shear_range=shear_range,
        brightness_range=brightness_range,
        validation_split=validation_split,
    )

    datagen_validacion = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=validation_split,
    )

    generador_entrenamiento = datagen_entrenamiento.flow_from_directory(
        ruta_base,
        target_size=objetivo,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        seed=seed,
    )

    generador_validacion = datagen_validacion.flow_from_directory(
        ruta_base,
        target_size=objetivo,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        seed=seed,
    )

    class_indices = generador_entrenamiento.class_indices
    return generador_entrenamiento, generador_validacion, class_indices
