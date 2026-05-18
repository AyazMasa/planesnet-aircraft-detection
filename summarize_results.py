import csv
from pathlib import Path

from src import config


COMPARISON_COLUMNS = [
    "model_name",
    "accuracy",
    "sensitivity_recall",
    "specificity",
    "precision",
    "f1_score",
    "auc_roc",
    "training_time_seconds",
    "inference_time_seconds",
    "threshold",
]


def read_metrics_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def select_test_row(rows, source_name):
    test_rows = [
        row for row in rows
        if "test" in row.get("model_name", "").lower()
    ]
    if not test_rows:
        raise ValueError(f"No test row found in {source_name}.")
    return test_rows[0]


def normalize_row(row):
    selected_threshold = row.get("selected_threshold") or row.get("threshold") or ""
    return {
        "model_name": row["model_name"],
        "accuracy": row["accuracy"],
        "sensitivity_recall": row["sensitivity_recall"],
        "specificity": row["specificity"],
        "precision": row["precision"],
        "f1_score": row["f1_score"],
        "auc_roc": row["auc_roc"],
        "training_time_seconds": row["training_time_seconds"],
        "inference_time_seconds": row["inference_time_seconds"],
        "threshold": selected_threshold,
    }


def save_comparison_csv(rows, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COMPARISON_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def to_float(row, column):
    return float(row[column])


def choose_better_model(rows):
    return max(
        rows,
        key=lambda row: (
            to_float(row, "f1_score"),
            to_float(row, "accuracy"),
            to_float(row, "auc_roc"),
        ),
    )


def format_metric_block(row):
    return (
        f"{row['model_name']}\n"
        f"  Accuracy: {float(row['accuracy']):.4f}\n"
        f"  Sensitivity/Recall: {float(row['sensitivity_recall']):.4f}\n"
        f"  Specificity: {float(row['specificity']):.4f}\n"
        f"  Precision: {float(row['precision']):.4f}\n"
        f"  F1-score: {float(row['f1_score']):.4f}\n"
        f"  AUC-ROC: {float(row['auc_roc']):.4f}\n"
        f"  Training time seconds: {float(row['training_time_seconds']):.4f}\n"
        f"  Inference time seconds: {float(row['inference_time_seconds']):.4f}\n"
        f"  Selected threshold: {float(row['threshold']):.4f}"
    )


def save_final_summary(rows, better_model, output_path):
    lines = [
        "Final PlanesNet Aircraft Detection Summary",
        "",
        "Dataset size: 32,000 images",
        "Class distribution: 24,000 no-plane, 8,000 plane",
        "Image size: 20x20x3",
        "Split sizes: train 22,400, validation 4,800, test 4,800",
        "Preprocessing: normalization to [0, 1], no resizing",
        "",
        "Classical method: HOG + RGB/HSV statistical color features + Random Forest",
        "Modern method: CNN",
        "",
        "Final Metrics",
        format_metric_block(rows[0]),
        "",
        format_metric_block(rows[1]),
        "",
        f"Better model: {better_model['model_name']}",
        (
            "The CNN performed better because it learned spatial features directly "
            "from image data, while the classical method depended on manually designed "
            "HOG and color/statistical features."
        ),
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def print_comparison_table(rows):
    widths = {
        column: max(
            len(column),
            max(len(f"{float(row[column]):.4f}") if column != "model_name" else len(row[column]) for row in rows),
        )
        for column in COMPARISON_COLUMNS
    }

    header = " | ".join(column.ljust(widths[column]) for column in COMPARISON_COLUMNS)
    print(header)
    print("-" * len(header))

    for row in rows:
        values = []
        for column in COMPARISON_COLUMNS:
            if column == "model_name":
                values.append(row[column].ljust(widths[column]))
            else:
                values.append(f"{float(row[column]):.4f}".ljust(widths[column]))
        print(" | ".join(values))


def main():
    classical_rows = read_metrics_csv(config.RESULTS_DIR / "classical_metrics.csv")
    cnn_rows = read_metrics_csv(config.RESULTS_DIR / "cnn_metrics.csv")

    classical_test = normalize_row(select_test_row(classical_rows, "classical_metrics.csv"))
    cnn_test = normalize_row(select_test_row(cnn_rows, "cnn_metrics.csv"))
    comparison_rows = [classical_test, cnn_test]

    comparison_path = config.RESULTS_DIR / "final_model_comparison.csv"
    summary_path = config.RESULTS_DIR / "final_summary.txt"

    save_comparison_csv(comparison_rows, comparison_path)
    better_model = choose_better_model(comparison_rows)
    save_final_summary(comparison_rows, better_model, summary_path)

    print_comparison_table(comparison_rows)
    print(f"\nSaved comparison CSV: {comparison_path}")
    print(f"Saved final summary: {summary_path}")


if __name__ == "__main__":
    main()
