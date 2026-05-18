import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.data_loader import create_splits, load_planesnet_dataset


def load_cnn_model_and_threshold():
    import tensorflow as tf

    if not config.CNN_MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved CNN model not found: {config.CNN_MODEL_PATH}")
    if not config.CNN_THRESHOLD_PATH.exists():
        raise FileNotFoundError(f"Saved CNN threshold not found: {config.CNN_THRESHOLD_PATH}")

    model = tf.keras.models.load_model(config.CNN_MODEL_PATH)
    threshold = float(config.CNN_THRESHOLD_PATH.read_text(encoding="utf-8").strip())
    return model, threshold, tf


def find_first_conv2d_layer(model, tf):
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
    raise ValueError("No Conv2D layer found in the saved CNN model.")


def normalize_for_display(array):
    array = np.asarray(array, dtype=np.float32)
    min_value = array.min()
    max_value = array.max()
    if max_value == min_value:
        return np.zeros_like(array)
    return (array - min_value) / (max_value - min_value)


def plot_first_layer_filters(conv_layer, output_path):
    filters, _ = conv_layer.get_weights()
    filter_count = min(16, filters.shape[-1])

    cols = 4
    rows = int(np.ceil(filter_count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8, 8))
    axes = np.asarray(axes).reshape(-1)

    for axis in axes:
        axis.axis("off")

    for idx in range(filter_count):
        image_filter = normalize_for_display(filters[:, :, :, idx])
        axes[idx].imshow(image_filter)
        axes[idx].set_title(f"Filter {idx + 1}", fontsize=9)

    fig.suptitle("First Conv2D Layer Filters", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def select_correct_aircraft_image(model, X_test, y_test, threshold):
    probabilities = model.predict(X_test, batch_size=config.CNN_BATCH_SIZE, verbose=0).ravel()
    predictions = (probabilities >= threshold).astype(np.int64)

    correct_aircraft_indices = np.where((y_test == 1) & (predictions == 1))[0]
    if len(correct_aircraft_indices) == 0:
        raise ValueError("No correctly classified aircraft image found in the test set.")

    selected_index = int(correct_aircraft_indices[0])
    return X_test[selected_index], probabilities[selected_index], selected_index


def plot_activation_maps(model, tf, conv_layer, image, probability, output_path):
    activation_model = tf.keras.Model(inputs=model.inputs, outputs=conv_layer.output)
    activation_maps = activation_model.predict(image[np.newaxis, ...], verbose=0)[0]
    channel_strength = activation_maps.mean(axis=(0, 1))
    top_channels = np.argsort(channel_strength)[::-1][:16]
    map_count = len(top_channels)

    total_plots = map_count + 1
    cols = 5
    rows = int(np.ceil(total_plots / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, rows * 2.2))
    axes = np.asarray(axes).reshape(-1)

    for axis in axes:
        axis.axis("off")

    axes[0].imshow(image)
    axes[0].set_title(f"Aircraft\nCNN prob: {probability:.3f}", fontsize=9)

    for plot_idx, channel_idx in enumerate(top_channels):
        axes[plot_idx + 1].imshow(activation_maps[:, :, channel_idx], cmap="gray")
        axes[plot_idx + 1].set_title(
            f"Ch {channel_idx}\nMean: {channel_strength[channel_idx]:.3f}",
            fontsize=8,
        )

    fig.suptitle(f"First Conv2D Top Activation Maps - CNN prob: {probability:.3f}", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    config.ensure_directories()

    model, threshold, tf = load_cnn_model_and_threshold()
    first_conv_layer = find_first_conv2d_layer(model, tf)

    print(f"Loaded CNN model: {config.CNN_MODEL_PATH}")
    print(f"Loaded CNN threshold: {threshold:.2f}")
    print(f"First Conv2D layer: {first_conv_layer.name}")

    X, y, _ = load_planesnet_dataset(max_samples=config.MAX_SAMPLES, verbose=True)
    _, _, X_test, _, _, y_test = create_splits(X, y)

    selected_image, selected_probability, selected_index = select_correct_aircraft_image(
        model,
        X_test,
        y_test,
        threshold,
    )
    print(
        "Selected correctly classified aircraft image "
        f"from test index {selected_index} with probability {selected_probability:.3f}."
    )

    filters_path = config.FIGURES_DIR / "cnn_first_layer_filters.png"
    activations_path = config.FIGURES_DIR / "cnn_activation_maps.png"

    plot_first_layer_filters(first_conv_layer, filters_path)
    plot_activation_maps(
        model,
        tf,
        first_conv_layer,
        selected_image,
        selected_probability,
        activations_path,
    )

    print(f"Saved first-layer filters: {filters_path}")
    print(f"Saved activation maps: {activations_path}")


if __name__ == "__main__":
    main()
