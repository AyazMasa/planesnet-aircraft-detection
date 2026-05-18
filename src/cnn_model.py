from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from src import config
from src.metrics import evaluate_binary_classifier

try:
    import tensorflow as tf
except ImportError as exc:
    raise ImportError(
        "TensorFlow is required for cnn_model.py. Install requirements.txt before running main_cnn.py."
    ) from exc


@dataclass
class ThresholdSearchResult:
    threshold: float
    metrics: dict
    passed_requirements: bool


def set_cnn_seed(seed=config.RANDOM_SEED):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_cnn_model(input_shape=config.INPUT_SHAPE):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.CNN_LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def compute_training_class_weights(y_train):
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(class_label): float(weight) for class_label, weight in zip(classes, weights)}


def build_callbacks(model_path=config.CNN_MODEL_PATH):
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]


def train_cnn(model, X_train, y_train, X_val, y_val):
    class_weights = compute_training_class_weights(y_train)
    print(f"Class weights: {class_weights}")

    start_time = perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.CNN_EPOCHS,
        batch_size=config.CNN_BATCH_SIZE,
        class_weight=class_weights,
        callbacks=build_callbacks(config.CNN_MODEL_PATH),
        verbose=2,
    )
    training_duration = perf_counter() - start_time
    return history, training_duration


def predict_probabilities(model, X):
    start_time = perf_counter()
    probabilities = model.predict(X, batch_size=config.CNN_BATCH_SIZE, verbose=0).ravel()
    inference_duration = perf_counter() - start_time
    return probabilities, inference_duration


def _passes_cnn_requirements(metrics):
    return all(
        metrics[metric_name] >= required_value
        for metric_name, required_value in config.CNN_REQUIRED_THRESHOLDS.items()
    )


def tune_threshold_on_validation(y_val, val_probabilities):
    thresholds = np.round(
        np.arange(
            config.CNN_THRESHOLD_MIN,
            config.CNN_THRESHOLD_MAX + config.CNN_THRESHOLD_STEP / 2,
            config.CNN_THRESHOLD_STEP,
        ),
        2,
    )

    candidates = []
    for threshold in thresholds:
        y_pred = (val_probabilities >= threshold).astype(np.int64)
        metrics = evaluate_binary_classifier(
            y_val,
            y_pred,
            val_probabilities,
            model_name="CNN validation",
            threshold=float(threshold),
        )
        candidates.append(ThresholdSearchResult(threshold, metrics, _passes_cnn_requirements(metrics)))

    passing_candidates = [candidate for candidate in candidates if candidate.passed_requirements]
    if passing_candidates:
        return max(
            passing_candidates,
            key=lambda candidate: (
                candidate.metrics["f1_score"],
                candidate.metrics["accuracy"],
                candidate.metrics["specificity"],
            ),
        )

    return max(
        candidates,
        key=lambda candidate: (
            candidate.metrics["f1_score"],
            candidate.metrics["accuracy"],
            candidate.metrics["specificity"],
        ),
    )

