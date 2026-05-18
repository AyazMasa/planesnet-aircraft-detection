from pathlib import Path

import numpy as np
from joblib import dump, load
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog
from skimage.filters import gaussian
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src import config
from src.metrics import evaluate_binary_classifier


def extract_hog_features(images, apply_blur=config.APPLY_GAUSSIAN_BLUR):
    """
    Convert RGB images to grayscale and extract HOG features.

    Images are not resized. They are expected to already be normalized 20x20 RGB
    arrays from data_loader.py.
    """
    features = []
    for image in images:
        gray = rgb2gray(image)
        if apply_blur:
            gray = gaussian(gray, sigma=config.GAUSSIAN_SIGMA, preserve_range=True)

        feature_vector = hog(
            gray,
            orientations=config.HOG_ORIENTATIONS,
            pixels_per_cell=config.HOG_PIXELS_PER_CELL,
            cells_per_block=config.HOG_CELLS_PER_BLOCK,
            block_norm=config.HOG_BLOCK_NORM,
            feature_vector=True,
        )
        features.append(feature_vector)

    return np.asarray(features, dtype=np.float32)


def extract_color_features(images):
    """
    Extract simple RGB and HSV statistics from normalized RGB images.

    Per image this returns 18 features:
    RGB mean/std/min/max and HSV mean/std.
    """
    images = np.asarray(images, dtype=np.float32)

    rgb_mean = images.mean(axis=(1, 2))
    rgb_std = images.std(axis=(1, 2))
    rgb_min = images.min(axis=(1, 2))
    rgb_max = images.max(axis=(1, 2))

    hsv_images = rgb2hsv(images)
    hsv_mean = hsv_images.mean(axis=(1, 2))
    hsv_std = hsv_images.std(axis=(1, 2))

    return np.concatenate(
        [rgb_mean, rgb_std, rgb_min, rgb_max, hsv_mean, hsv_std],
        axis=1,
    ).astype(np.float32)


def extract_combined_features(images, apply_blur=config.APPLY_GAUSSIAN_BLUR):
    """Concatenate HOG features with RGB/HSV statistical features."""
    hog_features = extract_hog_features(images, apply_blur=apply_blur)
    color_features = extract_color_features(images)
    return np.concatenate([hog_features, color_features], axis=1).astype(np.float32)


def build_hog_linear_svm_pipeline():
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svm",
                LinearSVC(
                    class_weight="balanced",
                    C=1.0,
                    random_state=config.RANDOM_SEED,
                    max_iter=10000,
                    dual=False,
                ),
            ),
        ]
    )


class HogLinearSvmClassifier:
    """Small wrapper that keeps HOG extraction with the sklearn SVM pipeline."""

    def __init__(self, apply_blur=config.APPLY_GAUSSIAN_BLUR):
        self.apply_blur = apply_blur
        self.pipeline = build_hog_linear_svm_pipeline()

    def fit(self, X, y):
        X_hog = extract_hog_features(X, apply_blur=self.apply_blur)
        self.pipeline.fit(X_hog, y)
        return self

    def decision_function(self, X):
        X_hog = extract_hog_features(X, apply_blur=self.apply_blur)
        return self.pipeline.decision_function(X_hog)

    def predict(self, X, threshold=0.0):
        scores = self.decision_function(X)
        return (scores >= threshold).astype(np.int64)

    def predict_with_scores(self, X, threshold=0.0):
        scores = self.decision_function(X)
        predictions = (scores >= threshold).astype(np.int64)
        return predictions, scores


class HogColorRandomForestClassifier:
    """Random Forest classifier using HOG plus color/statistical features."""

    def __init__(self, apply_blur=config.APPLY_GAUSSIAN_BLUR):
        self.apply_blur = apply_blur
        self.model = RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=config.RANDOM_SEED,
            n_jobs=-1,
        )

    def fit(self, X, y):
        features = extract_combined_features(X, apply_blur=self.apply_blur)
        self.model.fit(features, y)
        return self

    def predict_proba(self, X):
        features = extract_combined_features(X, apply_blur=self.apply_blur)
        return self.model.predict_proba(features)

    def predict(self, X):
        features = extract_combined_features(X, apply_blur=self.apply_blur)
        return self.model.predict(features)

    def predict_with_scores(self, X, threshold=0.5):
        probabilities_by_class = self.predict_proba(X)
        class_one_index = list(self.model.classes_).index(1)
        probabilities = probabilities_by_class[:, class_one_index]
        predictions = (probabilities >= threshold).astype(np.int64)
        return predictions, probabilities


def _passes_classical_requirements(metrics):
    return all(
        metrics[metric_name] > required_value
        for metric_name, required_value in config.CLASSICAL_REQUIRED_THRESHOLDS.items()
    )


def tune_classical_threshold(
    y_val,
    val_scores,
    model_name="HOG + color/statistical features + Random Forest validation",
):
    """
    Select a classical decision threshold using validation probabilities/scores.

    For the Random Forest main method, val_scores are class-1 probabilities and
    thresholds are searched from 0.10 to 0.90 in 0.01 steps.
    """
    val_scores = np.asarray(val_scores, dtype=np.float64)
    thresholds = np.round(np.arange(0.10, 0.90 + 0.005, 0.01), 2)

    candidates = []
    for threshold in thresholds:
        y_pred = (val_scores >= threshold).astype(np.int64)
        metrics = evaluate_binary_classifier(
            y_val,
            y_pred,
            val_scores,
            model_name=model_name,
            threshold=float(threshold),
        )
        candidates.append(
            {
                "threshold": float(threshold),
                "metrics": metrics,
                "passes_requirements": _passes_classical_requirements(metrics),
            }
        )

    passing_candidates = [
        candidate for candidate in candidates if candidate["passes_requirements"]
    ]
    if passing_candidates:
        selected = max(
            passing_candidates,
            key=lambda candidate: (
                candidate["metrics"]["f1_score"],
                candidate["metrics"]["accuracy"],
                candidate["metrics"]["specificity"],
            ),
        )
    else:
        print(
            "WARNING: No validation threshold satisfied all classical requirements. "
            "Using the threshold with highest validation F1-score."
        )
        selected = max(
            candidates,
            key=lambda candidate: (
                candidate["metrics"]["f1_score"],
                candidate["metrics"]["accuracy"],
                candidate["metrics"]["specificity"],
            ),
        )

    return selected["threshold"], selected["metrics"], selected["passes_requirements"]


def build_random_forest_classifier():
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )


def save_classical_model(model, output_path=config.CLASSICAL_MODEL_PATH):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dump(model, output_path)


def load_classical_model(model_path=config.CLASSICAL_MODEL_PATH):
    return load(model_path)


def save_classical_threshold(threshold, output_path=config.CLASSICAL_THRESHOLD_PATH):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(f"{float(threshold):.6f}", encoding="utf-8")


def load_classical_threshold(threshold_path=config.CLASSICAL_THRESHOLD_PATH):
    threshold_path = Path(threshold_path)
    if not threshold_path.exists():
        raise FileNotFoundError(f"Saved classical threshold not found: {threshold_path}")
    return float(threshold_path.read_text(encoding="utf-8").strip())


def decision_scores_to_probability(scores):
    """Convert LinearSVC decision scores to a probability-like display value."""
    scores = np.asarray(scores, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-scores))
