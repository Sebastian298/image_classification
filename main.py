"""
Main orchestrator for the Animal Image Classification System.

Single entry point to run all project operations: download data, train,
predict, tune, and cross-validate.

Usage:
    python main.py download
    python main.py train --model custom_cnn --epochs 20
    python main.py predict --images data/animales
    python main.py tune --trials 5
    python main.py cross-validate --folds 5
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DATA = PROJECT_ROOT / "data" / "animales"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs"
DEFAULT_MODEL = DEFAULT_OUTPUT / "best_model.keras"


def cmd_download(args: argparse.Namespace) -> None:
    """Download the Animals-10 dataset."""
    from src.data.download_dataset import download_animals10

    print("Downloading Animals-10 dataset from Kaggle...")
    print("Ensure you have Kaggle API credentials in ~/.kaggle/kaggle.json")
    output_dir = download_animals10(args.data)
    print(f"Dataset ready at: {output_dir}")


def cmd_train(args: argparse.Namespace) -> None:
    """Train a model."""
    from src.training.train import train_and_evaluate

    if not args.data.exists():
        print(f"Data not found: {args.data}. Run: python main.py download", file=sys.stderr)
        sys.exit(1)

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
    print(f"Class indices saved to {args.output / 'class_indices.json'}")


def cmd_predict(args: argparse.Namespace) -> None:
    """Run predictions and visualize classification results."""
    from src.predictor import predict_and_print, visualize_predictions

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}. Train first: python main.py train", file=sys.stderr)
        sys.exit(1)

    class_indices_path = args.output / "class_indices.json"
    if not class_indices_path.exists():
        class_indices_path = None

    images_path = args.images if args.images else args.data
    if not images_path.exists():
        print(f"Images path not found: {images_path}", file=sys.stderr)
        sys.exit(1)

    data_path = args.data

    print("\n--- Classification Results ---")
    predict_and_print(
        model_path=model_path,
        images_path=images_path,
        class_indices_path=class_indices_path,
        data_path=data_path,
    )

    if args.visualize:
        out_fig = args.output / "predictions_visualization.png"
        visualize_predictions(
            model_path=model_path,
            images_path=images_path,
            output_path=out_fig,
            class_indices_path=class_indices_path,
            num_images=args.num_images,
        )
        print(f"\nVisualization saved to {out_fig}")


def cmd_tune(args: argparse.Namespace) -> None:
    """Run hyperparameter tuning."""
    from src.data.generators import crear_generadores_datos
    from src.evaluation.hyperparameter_tuning import run_hyperparameter_search

    if not args.data.exists():
        print(f"Data not found: {args.data}. Run: python main.py download", file=sys.stderr)
        sys.exit(1)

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


def cmd_cross_validate(args: argparse.Namespace) -> None:
    """Run k-fold cross-validation."""
    from src.data.generators import crear_generadores_datos
    from src.evaluation.cross_validation import run_cross_validation_with_generators
    from src.models.builder import build_model

    if not args.data.exists():
        print(f"Data not found: {args.data}. Run: python main.py download", file=sys.stderr)
        sys.exit(1)

    def create_generators(fold: int):
        return crear_generadores_datos(
            ruta_base=args.data,
            batch_size=args.batch_size,
            seed=42 + fold,
        )[0:2]

    train_gen, _ = crear_generadores_datos(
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


def main() -> None:
    """Parse arguments and dispatch to the appropriate command."""
    parser = argparse.ArgumentParser(
        description="Animal Image Classification System - Main orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py download
  python main.py train --model custom_cnn --epochs 20
  python main.py predict --visualize
  python main.py predict --images data/animales/cat --num-images 8
  python main.py tune --trials 5
  python main.py cross-validate --folds 5
        """,
    )
    parser.add_argument(
        "command",
        choices=["download", "train", "predict", "tune", "cross-validate"],
        help="Command to run",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to dataset (data/animales)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output directory for models and results",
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
        help="Model architecture (for train, tune, cross-validate)",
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
        "--trials",
        type=int,
        default=5,
        help="Number of tuning trials (with tune)",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of folds (with cross-validate)",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=None,
        help="Path to images or directory for prediction (default: data/animales)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save visualization figure when predicting",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=12,
        help="Number of images to show in visualization",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to trained model file (for predict). Default: outputs/best_model.keras",
    )

    args = parser.parse_args()

    if args.command == "predict":
        args.model = args.model_path or args.output / "best_model.keras"

    commands = {
        "download": cmd_download,
        "train": cmd_train,
        "predict": cmd_predict,
        "tune": cmd_tune,
        "cross-validate": cmd_cross_validate,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
