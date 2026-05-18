from pathlib import Path

import numpy as np

from src import config
from src.classical_model import (
    load_classical_model,
    load_classical_threshold,
)
from src.data_loader import create_splits, load_planesnet_dataset
from src.visualization import plot_demo_predictions


CURRENT_CLASSICAL_MODEL_PATH = config.MODELS_DIR / "hog_color_random_forest.joblib"
CURRENT_CLASSICAL_THRESHOLD_PATH = config.RESULTS_DIR / "classical_threshold.txt"


def load_cnn_model_and_threshold(
    model_path=config.CNN_MODEL_PATH,
    threshold_path=config.CNN_THRESHOLD_PATH,
):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError("TensorFlow is required to load the saved CNN model.") from exc

    model_path = Path(model_path)
    threshold_path = Path(threshold_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Saved CNN model not found: {model_path}")
    if not threshold_path.exists():
        raise FileNotFoundError(f"Saved CNN threshold not found: {threshold_path}")

    model = tf.keras.models.load_model(model_path)
    threshold = float(threshold_path.read_text(encoding="utf-8").strip())
    return model, threshold


def load_current_classical_model_and_threshold():
    model = load_classical_model(CURRENT_CLASSICAL_MODEL_PATH)
    threshold = load_classical_threshold(CURRENT_CLASSICAL_THRESHOLD_PATH)
    return model, threshold


def _print_demo_table(rows):
    headers = [
        "index",
        "true",
        "cnn_prob",
        "cnn_pred",
        "rf_prob",
        "rf_pred",
    ]
    widths = {header: len(header) for header in headers}
    for row in rows:
        for header in headers:
            widths[header] = max(widths[header], len(str(row[header])))

    header_line = " | ".join(header.ljust(widths[header]) for header in headers)
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        print(" | ".join(str(row[header]).ljust(widths[header]) for header in headers))


def run_demo(sample_count=10, output_path=config.FIGURES_DIR / "demo_predictions.png"):
    config.ensure_directories()

    cnn_model, cnn_threshold = load_cnn_model_and_threshold()
    classical_model, classical_threshold = load_current_classical_model_and_threshold()

    X, y, _ = load_planesnet_dataset(max_samples=config.MAX_SAMPLES, verbose=True)
    _, _, X_test, _, _, y_test = create_splits(X, y)

    rng = np.random.default_rng(config.RANDOM_SEED)
    sample_count = min(sample_count, len(y_test))
    sample_indices = rng.choice(len(y_test), size=sample_count, replace=False)

    X_sample = X_test[sample_indices]
    y_sample = y_test[sample_indices]

    cnn_prob = cnn_model.predict(X_sample, batch_size=config.CNN_BATCH_SIZE, verbose=0).ravel()
    cnn_pred = (cnn_prob >= cnn_threshold).astype(np.int64)

    rf_probabilities = classical_model.predict_proba(X_sample)
    class_one_index = list(classical_model.model.classes_).index(1)
    rf_prob = rf_probabilities[:, class_one_index]
    rf_pred = (rf_prob >= classical_threshold).astype(np.int64)

    rows = []
    for row_idx in range(sample_count):
        rows.append(
            {
                "index": int(sample_indices[row_idx]),
                "true": config.CLASS_NAMES[int(y_sample[row_idx])],
                "cnn_prob": f"{cnn_prob[row_idx]:.3f}",
                "cnn_pred": config.CLASS_NAMES[int(cnn_pred[row_idx])],
                "rf_prob": f"{rf_prob[row_idx]:.3f}",
                "rf_pred": config.CLASS_NAMES[int(rf_pred[row_idx])],
            }
        )

    print(f"Selected CNN threshold: {cnn_threshold:.2f}")
    print(f"Selected classical threshold: {classical_threshold:.6f}")
    print("Classical probability is the Random Forest probability for class 1.")
    _print_demo_table(rows)

    plot_demo_predictions(
        X_sample,
        y_sample,
        cnn_prob,
        cnn_pred,
        rf_prob,
        rf_pred,
        output_path,
    )
    print(f"Saved demo figure: {output_path}")
