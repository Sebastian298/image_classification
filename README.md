# Animal Image Classification System

A deep learning system for classifying animal species from images. The project implements custom CNNs, transfer learning with pre-trained models, cross-validation, confusion matrix analysis, and hyperparameter optimization.

## Requirements

- Python 3.10 to 3.12 (TensorFlow does not yet support Python 3.13+)
- TensorFlow 2.12+
- 8GB+ RAM recommended (16GB for transfer learning)
- GPU optional but recommended for faster training

## Setup

1. Create and activate the virtual environment:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate  # Linux/macOS
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset:

   ```bash
   python main.py download
   ```

   Or: `python scripts/download_data.py`

   This downloads the Animals-10 dataset from Kaggle and organizes it into `data/animales/` with one folder per class (cat, dog, horse, etc.).

## Dataset

The system uses the [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) dataset from Kaggle. Images are organized as:

```
data/animales/
├── cat/
├── dog/
├── horse/
├── butterfly/
├── chicken/
├── cow/
├── elephant/
├── sheep/
├── spider/
└── squirrel/
```

For Kaggle download, ensure you have:
- A Kaggle account
- API credentials in `~/.kaggle/kaggle.json` (or `%USERPROFILE%\.kaggle\kaggle.json` on Windows)

## Usage

All operations can be run via the main orchestrator `main.py`:

### Download Dataset

```bash
python main.py download
```

### Training

Train a custom CNN:

```bash
python main.py train --model custom_cnn --epochs 20
```

Train with transfer learning (MobileNetV2):

```bash
python main.py train --model mobilenet --epochs 15
```

Available models: `custom_cnn`, `custom_cnn_medium`, `custom_cnn_deep`, `vgg16`, `mobilenet`, `resnet50`

### Prediction and Visualization

After training, run predictions to see which animals are classified and their results:

```bash
# Print classification results (predicted class, confidence, top 3)
python main.py predict

# Also save a visualization figure with images and predictions
python main.py predict --visualize

# Predict on a specific folder (e.g., only cat images)
python main.py predict --images data/animales/cat --num-images 8 --visualize
```

Output shows: image name, predicted class, confidence score, and top 3 predictions per image.

### Hyperparameter Tuning

```bash
python main.py tune --trials 5
```

### Cross-Validation

```bash
python main.py cross-validate --folds 5
```

### Alternative: Scripts

You can also use the individual scripts:

```bash
python scripts/download_data.py
python scripts/run_training.py --model custom_cnn --epochs 20
```

## Project Structure

```
image_classification/
├── main.py             # Main orchestrator (download, train, predict, tune, cross-validate)
├── src/
│   ├── data/           # Data download and generators
│   ├── models/         # CNN and transfer learning models
│   ├── evaluation/     # Cross-validation, confusion matrix, tuning
│   ├── predictor.py    # Prediction and visualization
│   └── training/       # Training pipeline
├── scripts/            # CLI entry points (download_data, run_training)
├── data/               # Dataset (created by download script)
└── docs/               # Documentation
```

## Configuration

- Default image size: 224x224
- Default batch size: 32
- Validation split: 20%
- Data augmentation: rotation, shifts, flips, zoom, brightness

## License

This project is for educational purposes. The Animals-10 dataset has its own license terms on Kaggle.
