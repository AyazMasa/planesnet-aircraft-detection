from time import perf_counter

from src import config
from src.classical_model import (
    HogColorRandomForestClassifier,
    save_classical_model,
    save_classical_threshold,
    tune_classical_threshold,
)
from src.data_loader import create_splits, load_planesnet_dataset
from src.metrics import evaluate_binary_classifier, print_metrics, save_metrics_csv
from src.visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_example_images,
    plot_hard_cases,
    plot_roc_curve,
)


def _compare_to_thresholds(metrics, thresholds, strict=True):
    print("Required threshold comparison")
    for metric_name, required_value in thresholds.items():
        actual_value = metrics[metric_name]
        passed = actual_value > required_value if strict else actual_value >= required_value
        status = "PASS" if passed else "FAIL"
        operator = ">" if strict else ">="
        print(f"  {metric_name}: {actual_value:.4f} {operator} {required_value:.2f} [{status}]")


def _write_summary(
    path,
    dataset_info,
    split_sizes,
    training_time,
    inference_time,
    selected_threshold,
    metrics,
):
    lines = [
        "PlanesNet Classical Experiment Summary",
        "",
        f"Dataset source: {dataset_info['source']}",
        f"Full dataset size: {dataset_info['full_dataset_size']}",
        f"Images actually used: {dataset_info['used_sample_size']}",
        f"Class distribution: {dataset_info['class_distribution']}",
        "Images resized: No",
        "Images normalized: Yes",
        f"Split sizes: {split_sizes}",
        "Model: HOG + color/statistical features + RandomForestClassifier",
        f"Gaussian blur applied: {config.APPLY_GAUSSIAN_BLUR}",
        f"Training time seconds: {training_time:.4f}",
        f"Test inference time seconds: {inference_time:.4f}",
        f"Selected threshold: {selected_threshold:.6f}",
        f"Final test metrics: {metrics}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    config.ensure_directories()

    X, y, dataset_info = load_planesnet_dataset(max_samples=config.MAX_SAMPLES, verbose=True)
    X_train, X_val, X_test, y_train, y_val, y_test = create_splits(X, y)

    plot_class_distribution(y, config.FIGURES_DIR / "class_distribution.png")
    plot_example_images(X, y, config.FIGURES_DIR / "example_images.png")

    print("Classical model: HOG + color/statistical features + Random Forest")
    print("No resizing is used because PlanesNet images are already 20x20 RGB.")
    print("RGB images are converted to grayscale only for HOG feature extraction.")
    print("RGB and HSV channel statistics are added as color features.")
    print(f"Optional Gaussian blur enabled: {config.APPLY_GAUSSIAN_BLUR}")

    model = HogColorRandomForestClassifier(apply_blur=config.APPLY_GAUSSIAN_BLUR)

    start_time = perf_counter()
    model.fit(X_train, y_train)
    training_time = perf_counter() - start_time
    print(f"Training time: {training_time:.4f} seconds")

    _, val_scores = model.predict_with_scores(X_val)
    selected_threshold, val_metrics, threshold_passed = tune_classical_threshold(
        y_val,
        val_scores,
    )
    print(f"Selected classical threshold: {selected_threshold:.6f}")
    if threshold_passed:
        print("Selected threshold satisfies all validation requirements.")
    save_classical_threshold(selected_threshold, config.CLASSICAL_THRESHOLD_PATH)
    print(f"Saved selected threshold: {config.CLASSICAL_THRESHOLD_PATH}")

    start_time = perf_counter()
    test_pred, test_scores = model.predict_with_scores(
        X_test,
        threshold=selected_threshold,
    )
    inference_time = perf_counter() - start_time
    print(f"Test inference time: {inference_time:.4f} seconds")

    test_metrics = evaluate_binary_classifier(
        y_test,
        test_pred,
        test_scores,
        model_name="HOG + color/statistical features + Random Forest test",
        threshold=selected_threshold,
    )

    val_metrics["training_time_seconds"] = training_time
    val_metrics["inference_time_seconds"] = ""
    val_metrics["selected_threshold"] = selected_threshold
    test_metrics["training_time_seconds"] = training_time
    test_metrics["inference_time_seconds"] = inference_time
    test_metrics["selected_threshold"] = selected_threshold

    print_metrics(val_metrics)
    print_metrics(test_metrics)
    _compare_to_thresholds(test_metrics, config.CLASSICAL_REQUIRED_THRESHOLDS, strict=True)

    save_classical_model(model, config.CLASSICAL_MODEL_PATH)
    print(f"Saved model: {config.CLASSICAL_MODEL_PATH}")

    save_metrics_csv([val_metrics, test_metrics], config.RESULTS_DIR / "classical_metrics.csv")
    print(f"Saved metrics: {config.RESULTS_DIR / 'classical_metrics.csv'}")

    plot_confusion_matrix(
        y_test,
        test_pred,
        config.FIGURES_DIR / "classical_confusion_matrix.png",
        title="HOG + color/statistical features + Random Forest confusion matrix",
    )
    plot_roc_curve(
        y_test,
        test_scores,
        config.FIGURES_DIR / "classical_roc_curve.png",
        title="HOG + color/statistical features + Random Forest ROC curve",
    )
    plot_hard_cases(
        X_test,
        y_test,
        test_pred,
        test_scores,
        config.FIGURES_DIR / "classical_hard_cases.png",
        title="HOG + color/statistical features + Random Forest misclassified examples",
    )

    split_sizes = {
        "train": len(y_train),
        "validation": len(y_val),
        "test": len(y_test),
    }
    _write_summary(
        config.RESULTS_DIR / "experiment_summary.txt",
        dataset_info,
        split_sizes,
        training_time,
        inference_time,
        selected_threshold,
        test_metrics,
    )
    _write_summary(
        config.RESULTS_DIR / "classical_experiment_summary.txt",
        dataset_info,
        split_sizes,
        training_time,
        inference_time,
        selected_threshold,
        test_metrics,
    )


if __name__ == "__main__":
    main()
