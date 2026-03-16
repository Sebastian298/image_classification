"""
CLI script to train animal classification models.

Run from project root:
    python scripts/run_training.py --model custom_cnn --epochs 20
    python scripts/run_training.py --model mobilenet --epochs 15
    python scripts/run_training.py --tune --trials 5
    python scripts/run_training.py --cross-validate --folds 5
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))


def main() -> None:
    """Run training based on CLI arguments."""
    parser = argparse.ArgumentParser(description="Train animal classification model")
    parser.add_argument(
        "--data",
        type=Path,
        default=project_root / "data" / "animales",
        help="Path to dataset (data/animales)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="custom_cnn",
        choices=[
            "custom_cnn",
            "custom_cnn_medium",
            "custom_cnn_deep",
            "vgg16",
            "mobilenet",
            "resnet50",
        ],
        help="Model architecture",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Learning rate",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "outputs",
        help="Output directory for model and plots",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run hyperparameter tuning",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of tuning trials (with --tune)",
    )
    parser.add_argument(
        "--cross-validate",
        action="store_true",
        help="Run k-fold cross-validation",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of folds (with --cross-validate)",
    )
    args = parser.parse_args()

    if not args.data.exists():
        print(
            f"Data path not found: {args.data}. Run: python scripts/download_data.py",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.tune:
        _run_tuning(args)
    elif args.cross_validate:
        _run_cross_validation(args)
    else:
        _run_training(args)


def _run_training(args: argparse.Namespace) -> None:
    """Run standard training."""
    from src.training.train import train_and_evaluate

    print(f"Training {args.model} for {args.epochs} epochs...")
    result = train_and_evaluate(
        data_path=args.data,
        model_name=args.model,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    print("\nMetrics:")
    print(result["metrics"]["classification_report"])
    print(f"Model saved to {args.output}")


def _run_tuning(args: argparse.Namespace) -> None:
    """Run hyperparameter tuning."""
    from src.data.generators import crear_generadores_datos
    from src.evaluation.hyperparameter_tuning import run_hyperparameter_search

    train_gen, val_gen, class_indices = crear_generadores_datos(
        ruta_base=args.data,
        batch_size=args.batch_size,
    )
    num_classes = len(class_indices)

    print(f"Running hyperparameter search ({args.trials} trials)...")
    tuner, best_model, best_params = run_hyperparameter_search(
        train_generator=train_gen,
        val_generator=val_gen,
        num_classes=num_classes,
        max_trials=args.trials,
        epochs=min(10, args.epochs),
        directory=str(args.output / "tuning"),
        project_name="animal_classification",
    )
    print("Best hyperparameters:", best_params)
    args.output.mkdir(parents=True, exist_ok=True)
    best_model.save(args.output / "best_tuned_model.keras")
    print(f"Best model saved to {args.output / 'best_tuned_model.keras'}")


def _run_cross_validation(args: argparse.Namespace) -> None:
    """Run k-fold cross-validation."""
    from src.data.generators import crear_generadores_datos
    from src.evaluation.cross_validation import run_cross_validation_with_generators
    from src.models.builder import build_model

    def create_generators(fold: int):
        return crear_generadores_datos(
            ruta_base=args.data,
            batch_size=args.batch_size,
            seed=42 + fold,
        )[0:2]

    train_gen, val_gen = crear_generadores_datos(
        ruta_base=args.data,
        batch_size=args.batch_size,
    )
    num_classes = len(train_gen.class_indices)

    def build_fn():
        model = build_model(
            model_name=args.model,
            input_shape=(224, 224, 3),
            num_classes=num_classes,
        )
        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    print(f"Running {args.folds}-fold cross-validation...")
    result = run_cross_validation_with_generators(
        build_model_fn=build_fn,
        create_generators_fn=create_generators,
        k_folds=args.folds,
        epochs=min(10, args.epochs),
        verbose=1,
    )
    print(f"\nCross-validation results:")
    print(f"Mean accuracy: {result['mean_accuracy']:.4f} +/- {result['std_accuracy']:.4f}")
    print(f"Mean loss: {result['mean_loss']:.4f} +/- {result['std_loss']:.4f}")


if __name__ == "__main__":
    main()
