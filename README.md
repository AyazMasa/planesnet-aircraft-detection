# PlanesNet Aircraft Detection

## Overview

This is an academic computer vision and machine learning project for binary aircraft detection in small satellite image chips from the PlanesNet dataset. The project compares a classical feature-engineering approach with a convolutional neural network approach.

The repository is intended to contain source code and setup instructions only. The full dataset, generated figures, trained models, and experiment outputs are excluded because they are large or reproducible artifacts.

## Problem Statement

Given a 20x20 RGB satellite image chip, classify whether the image contains an aircraft:

- `0`: no-plane
- `1`: plane

The goal is to build a reproducible training pipeline, evaluate model performance with standard binary-classification metrics, and compare classical computer vision features against a CNN trained directly on image pixels.

## Dataset Note

The code expects the PlanesNet dataset to be available locally in one of these formats:

```text
data/planesnet/planesnet.json
```

or:

```text
data/planesnet/planesnet/*.png
```

The dataset is not committed to this repository. The local copy in this coursework folder contains a large JSON file and thousands of PNG chips, so it should remain untracked. See `data/README.md` for the expected local layout.

## Features

- Loads PlanesNet image chips from JSON, with PNG-folder fallback support.
- Normalizes image arrays to `float32` values in `[0, 1]`.
- Creates stratified train/validation/test splits.
- Trains a classical model using HOG features plus RGB/HSV statistical color features.
- Trains a TensorFlow/Keras CNN for binary image classification.
- Tunes decision thresholds on the validation set.
- Reports accuracy, sensitivity/recall, specificity, precision, F1-score, AUC-ROC, and confusion-matrix counts.
- Generates local figures such as class distribution plots, ROC curves, confusion matrices, training curves, hard-case examples, and demo predictions.

## Technologies Used

- Python 3.11
- NumPy
- Pillow
- scikit-learn
- scikit-image
- TensorFlow / Keras
- Matplotlib
- Joblib

## ML Pipeline

1. Load PlanesNet image chips and labels.
2. Normalize pixel values and keep the original 20x20 RGB resolution.
3. Split data into train, validation, and test sets using stratification.
4. Train the classical Random Forest pipeline:
   - Convert images to grayscale for HOG feature extraction.
   - Extract RGB and HSV color/statistical features.
   - Concatenate features and train a balanced Random Forest classifier.
5. Train the CNN pipeline:
   - Build a small convolutional network with batch normalization and dropout.
   - Use class weights, early stopping, learning-rate reduction, and checkpointing.
6. Tune classification thresholds on validation predictions.
7. Evaluate final metrics on the held-out test set.
8. Save generated metrics, figures, and trained model files locally under `outputs/`.

## Project Structure

```text
planesnet_aircraft_detection/
  README.md
  requirements.txt
  .gitignore
  main_classical.py              # Train/evaluate HOG + color Random Forest model
  main_cnn.py                    # Train/evaluate CNN model
  demo.py                        # Compare saved CNN and Random Forest predictions
  summarize_results.py           # Summarize locally generated metrics
  create_cnn_visualizations.py   # Visualize saved CNN filters/activation maps
  data/
    README.md                    # Dataset placement instructions
  src/
    __init__.py
    config.py                    # Paths and training configuration
    data_loader.py               # Dataset loading and stratified splits
    classical_model.py           # HOG/color feature extraction and Random Forest model
    cnn_model.py                 # TensorFlow/Keras CNN helpers
    demo_utils.py                # Saved-model demo utilities
    metrics.py                   # Binary-classification metrics and CSV output
    visualization.py             # Figure generation helpers
```

The following local folders are intentionally excluded from Git:

```text
.venv/
data/planesnet/
outputs/
```

## How to Run

Create and activate a virtual environment, then install dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3.11 -m pip install -r requirements.txt
```

Place the PlanesNet dataset in the expected local path:

```text
data/planesnet/planesnet.json
```

Run the classical model:

```powershell
py -3.11 .\main_classical.py
```

Run the CNN model:

```powershell
py -3.11 .\main_cnn.py
```

After both models have been trained and saved locally, run the demo:

```powershell
py -3.11 .\demo.py --samples 10
```

To make quick local experiments smaller, set `MAX_SAMPLES` in `src/config.py` to an integer. Use `MAX_SAMPLES = None` to train on the full local dataset.

## Results / Outputs

Running the training scripts generates local artifacts under `outputs/`, including:

- trained model files in `outputs/models/`
- metrics CSV files in `outputs/results/`
- selected threshold text files in `outputs/results/`
- confusion matrices, ROC curves, training curves, example images, hard cases, and demo prediction figures in `outputs/figures/`

These files are excluded from Git because they are generated artifacts. The trained Random Forest artifact is especially large, and trained models should be regenerated locally instead of committed.

## Limitations

- The repository does not include the full PlanesNet dataset.
- The repository does not include trained model files.
- The demo requires previously trained local model artifacts.
- Full training can take time depending on CPU/GPU availability.
- The model is trained only on 20x20 PlanesNet chips and is not a general satellite object-detection system.

## What I Learned

- How to structure a small computer vision training project.
- How to compare classical HOG/color features with a CNN model.
- How to use stratified splits for imbalanced binary classification.
- How to evaluate a classifier beyond accuracy using recall, specificity, precision, F1-score, AUC-ROC, and confusion-matrix counts.
- Why large datasets, virtual environments, model checkpoints, and generated outputs should be excluded from a public GitHub repository.

## Future Improvements

- Add lightweight unit tests for data loading, metric calculation, and feature extraction.
- Add a small CI workflow for syntax/import checks.
- Add command-line arguments for dataset path, output path, and sample size.
- Add experiment configuration files instead of editing constants directly in `src/config.py`.
- Add a more compact example dataset only if redistribution is allowed.
