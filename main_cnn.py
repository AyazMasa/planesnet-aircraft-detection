from src import config
from src.cnn_model import (
    build_cnn_model,
    predict_probabilities,
    set_cnn_seed,
    train_cnn,
    tune_threshold_on_validation,
)
from src.data_loader import create_splits, load_planesnet_dataset
from src.metrics import evaluate_binary_classifier, print_metrics, save_metrics_csv
from src.visualization import (
    plot_class_distribution,
    plot_cnn_training_curves,
    plot_confusion_matrix,
    plot_example_images,
    plot_hard_cases,
    plot_roc_curve,
)


def _compare_to_thresholds(metrics, thresholds):
    print("Required threshold comparison")
    for metric_name, required_value in thresholds.items():
        actual_value = metrics[metric_name]
        status = "PASS" if actual_value >= required_value else "FAIL"
        print(f"  {metric_name}: {actual_value:.4f} >= {required_value:.2f} [{status}]")


def _write_summary(path, dataset_info, split_sizes, training_time, inference_time, threshold, metrics):
    lines = [
        "PlanesNet CNN Experiment Summary",
        "",
        f"Dataset source: {dataset_info['source']}",
        f"Full dataset size: {dataset_info['full_dataset_size']}",
        f"Images actually used: {dataset_info['used_sample_size']}",
        f"Class distribution: {dataset_info['class_distribution']}",
        "Images resized: No",
        "Images normalized: Yes",
        f"Split sizes: {split_sizes}",
        "Model: 4 convolution layers with batch normalization and dropout",
        f"Training time seconds: {training_time:.4f}",
        f"Test inference time seconds: {inference_time:.4f}",
        f"Selected threshold: {threshold:.2f}",
        f"Final test metrics: {metrics}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    config.ensure_directories()
    set_cnn_seed(config.RANDOM_SEED)

    X, y, dataset_info = load_planesnet_dataset(max_samples=config.MAX_SAMPLES, verbose=True)
    X_train, X_val, X_test, y_train, y_val, y_test = create_splits(X, y)

    if config.MAX_SAMPLES is None:
        print("Dataset mode: whole dataset is used.")
    else:
        print(f"Dataset mode: stratified subset with MAX_SAMPLES={config.MAX_SAMPLES}.")
    print("No resizing is used because PlanesNet images are already 20x20 RGB.")
    print("Images are normalized to float32 values in [0, 1].")

    plot_class_distribution(y, config.FIGURES_DIR / "class_distribution.png")
    plot_example_images(X, y, config.FIGURES_DIR / "example_images.png")

    model = build_cnn_model(input_shape=config.INPUT_SHAPE)
    model.summary()

    history, training_time = train_cnn(model, X_train, y_train, X_val, y_val)
    print(f"Training duration: {training_time:.4f} seconds")

    val_probabilities, val_inference_time = predict_probabilities(model, X_val)
    print(f"Validation inference duration: {val_inference_time:.4f} seconds")

    threshold_result = tune_threshold_on_validation(y_val, val_probabilities)
    selected_threshold = threshold_result.threshold

    if threshold_result.passed_requirements:
        print(f"Selected threshold {selected_threshold:.2f} satisfies validation requirements.")
    else:
        print(
            "WARNING: No validation threshold satisfied all requirements. "
            f"Using threshold {selected_threshold:.2f} with highest validation F1."
        )

    config.CNN_THRESHOLD_PATH.write_text(f"{selected_threshold:.2f}", encoding="utf-8")
    print(f"Saved selected threshold: {config.CNN_THRESHOLD_PATH}")

    val_pred = (val_probabilities >= selected_threshold).astype("int64")
    val_metrics = evaluate_binary_classifier(
        y_val,
        val_pred,
        val_probabilities,
        model_name="CNN validation",
        threshold=selected_threshold,
    )

    test_probabilities, test_inference_time = predict_probabilities(model, X_test)
    test_pred = (test_probabilities >= selected_threshold).astype("int64")
    test_metrics = evaluate_binary_classifier(
        y_test,
        test_pred,
        test_probabilities,
        model_name="CNN test",
        threshold=selected_threshold,
    )

    val_metrics["training_time_seconds"] = training_time
    val_metrics["inference_time_seconds"] = val_inference_time
    val_metrics["selected_threshold"] = selected_threshold
    test_metrics["training_time_seconds"] = training_time
    test_metrics["inference_time_seconds"] = test_inference_time
    test_metrics["selected_threshold"] = selected_threshold

    print_metrics(val_metrics)
    print_metrics(test_metrics)
    _compare_to_thresholds(test_metrics, config.CNN_REQUIRED_THRESHOLDS)

    save_metrics_csv([val_metrics, test_metrics], config.RESULTS_DIR / "cnn_metrics.csv")
    print(f"Saved metrics: {config.RESULTS_DIR / 'cnn_metrics.csv'}")

    model.save(config.CNN_MODEL_PATH)
    print(f"Saved CNN model: {config.CNN_MODEL_PATH}")

    plot_confusion_matrix(
        y_test,
        test_pred,
        config.FIGURES_DIR / "cnn_confusion_matrix.png",
        title="CNN confusion matrix",
    )
    plot_roc_curve(
        y_test,
        test_probabilities,
        config.FIGURES_DIR / "cnn_roc_curve.png",
        title="CNN ROC curve",
    )
    plot_cnn_training_curves(history, config.FIGURES_DIR / "cnn_training_curves.png")
    plot_hard_cases(
        X_test,
        y_test,
        test_pred,
        test_probabilities,
        config.FIGURES_DIR / "cnn_hard_cases.png",
        title="CNN false negatives and false positives",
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
        test_inference_time,
        selected_threshold,
        test_metrics,
    )
    _write_summary(
        config.RESULTS_DIR / "cnn_experiment_summary.txt",
        dataset_info,
        split_sizes,
        training_time,
        test_inference_time,
        selected_threshold,
        test_metrics,
    )


if __name__ == "__main__":
    main()

