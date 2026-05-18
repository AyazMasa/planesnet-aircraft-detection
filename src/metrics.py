import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_auc(y_true, y_score):
    if y_score is None:
        return float("nan")

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    if len(np.unique(y_true)) < 2:
        return float("nan")

    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return float("nan")


def evaluate_binary_classifier(y_true, y_pred, y_score, model_name, threshold=None):
    """
    Evaluate a binary classifier.

    y_score can be a probability for class 1 or any continuous decision score.
    AUC-ROC works with either type of score.
    """
    y_true = np.asarray(y_true, dtype=np.int64)

    if y_pred is None:
        if y_score is None or threshold is None:
            raise ValueError("Provide y_pred or provide both y_score and threshold.")
        y_pred = (np.asarray(y_score) >= threshold).astype(np.int64)
    else:
        y_pred = np.asarray(y_pred, dtype=np.int64)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "model_name": model_name,
        "threshold": "" if threshold is None else float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": _safe_auc(y_true, y_score),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def save_metrics_csv(metrics_list, output_path):
    if isinstance(metrics_list, dict):
        metrics_list = [metrics_list]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    preferred_fields = [
        "model_name",
        "threshold",
        "accuracy",
        "sensitivity_recall",
        "specificity",
        "precision",
        "f1_score",
        "auc_roc",
        "TN",
        "FP",
        "FN",
        "TP",
        "training_time_seconds",
        "inference_time_seconds",
        "selected_threshold",
    ]
    all_fields = []
    for field in preferred_fields:
        if any(field in metrics for metrics in metrics_list):
            all_fields.append(field)
    for metrics in metrics_list:
        for field in metrics:
            if field not in all_fields:
                all_fields.append(field)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=all_fields)
        writer.writeheader()
        for metrics in metrics_list:
            writer.writerow(metrics)


def print_metrics(metrics_dict):
    print(f"Metrics for {metrics_dict.get('model_name', 'model')}")
    threshold = metrics_dict.get("threshold", "")
    if threshold != "":
        print(f"  Threshold: {float(threshold):.2f}")
    print(f"  Accuracy:           {metrics_dict['accuracy']:.4f}")
    print(f"  Sensitivity/Recall: {metrics_dict['sensitivity_recall']:.4f}")
    print(f"  Specificity:        {metrics_dict['specificity']:.4f}")
    print(f"  Precision:          {metrics_dict['precision']:.4f}")
    print(f"  F1-score:           {metrics_dict['f1_score']:.4f}")
    print(f"  AUC-ROC:            {metrics_dict['auc_roc']:.4f}")
    print(
        "  Confusion matrix: "
        f"TN={metrics_dict['TN']}, FP={metrics_dict['FP']}, "
        f"FN={metrics_dict['FN']}, TP={metrics_dict['TP']}"
    )

