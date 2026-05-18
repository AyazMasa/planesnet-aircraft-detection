import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from src import config


def _class_distribution(y):
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=2)
    return {
        "no-plane": int(counts[0]),
        "plane": int(counts[1]),
    }


def print_class_distribution(y, title="Class distribution"):
    distribution = _class_distribution(y)
    total = len(y)
    print(title)
    for class_name, count in distribution.items():
        percent = 100.0 * count / total if total else 0.0
        print(f"  {class_name}: {count} ({percent:.2f}%)")


def _reshape_json_images(image_data):
    images = np.asarray(image_data)

    if images.ndim == 2 and images.shape[1] == 1200:
        images = images.reshape((-1, 3, config.IMAGE_HEIGHT, config.IMAGE_WIDTH))
        images = images.transpose((0, 2, 3, 1))
    elif images.ndim == 4 and images.shape[1:] == config.INPUT_SHAPE:
        pass
    else:
        raise ValueError(
            "Expected PlanesNet image data with shape (N, 1200) or "
            f"(N, {config.IMAGE_HEIGHT}, {config.IMAGE_WIDTH}, {config.IMAGE_CHANNELS}), "
            f"got {images.shape}."
        )

    return images


def _normalize_images(images):
    images = images.astype(np.float32)
    if images.size and images.max() > 1.0:
        images /= 255.0
    return images


def _apply_stratified_subset(X, y, max_samples):
    if max_samples is None or max_samples >= len(y):
        return X, y

    if max_samples < 2:
        raise ValueError("MAX_SAMPLES must be at least 2 for binary stratified sampling.")

    indices = np.arange(len(y))
    subset_indices, _ = train_test_split(
        indices,
        train_size=max_samples,
        stratify=y,
        random_state=config.RANDOM_SEED,
    )
    subset_indices = np.sort(subset_indices)
    return X[subset_indices], y[subset_indices]


def load_from_json(json_path=config.PLANESNET_JSON):
    """Load PlanesNet images and labels from planesnet.json."""
    json_path = Path(json_path)
    print(f"Loading PlanesNet JSON: {json_path}")

    with json_path.open("r", encoding="utf-8") as file:
        planesnet = json.load(file)

    if "data" not in planesnet or "labels" not in planesnet:
        raise KeyError('planesnet.json must contain "data" and "labels" arrays.')

    X = _reshape_json_images(planesnet["data"])
    X = _normalize_images(X)
    y = np.asarray(planesnet["labels"], dtype=np.int64)

    if len(X) != len(y):
        raise ValueError(f"Image count ({len(X)}) and label count ({len(y)}) do not match.")

    return X, y


def _label_from_filename(path):
    name = path.name
    if name.startswith("1"):
        return 1
    if name.startswith("0"):
        return 0
    raise ValueError(f"Cannot infer label from filename: {name}")


def load_from_png_folder(image_dir=config.PLANESNET_IMAGE_DIR):
    """Fallback loader for PNG files in data/planesnet/planesnet/."""
    image_dir = Path(image_dir)
    print(f"JSON not found. Loading PNG files from: {image_dir}")

    if not image_dir.exists():
        raise FileNotFoundError(f"PNG folder not found: {image_dir}")

    image_paths = sorted(image_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG files found in: {image_dir}")

    images = []
    labels = []
    for image_path in image_paths:
        label = _label_from_filename(image_path)
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            array = np.asarray(image)

        expected_shape = config.INPUT_SHAPE
        if array.shape != expected_shape:
            raise ValueError(
                f"Expected {expected_shape} image shape, got {array.shape} for {image_path.name}."
            )

        images.append(array)
        labels.append(label)

    X = _normalize_images(np.asarray(images))
    y = np.asarray(labels, dtype=np.int64)
    return X, y


def load_planesnet_dataset(max_samples=config.MAX_SAMPLES, verbose=True):
    """
    Load the PlanesNet dataset from JSON, with PNG fallback.

    Returns:
        X: float32 images with shape (N, 20, 20, 3), normalized to [0, 1].
        y: int labels, 1 = plane and 0 = no-plane.
        dataset_info: dictionary with source and size details.
    """
    if config.PLANESNET_JSON.exists():
        X, y = load_from_json(config.PLANESNET_JSON)
        source = str(config.PLANESNET_JSON)
    else:
        X, y = load_from_png_folder(config.PLANESNET_IMAGE_DIR)
        source = str(config.PLANESNET_IMAGE_DIR)

    full_dataset_size = len(y)
    X, y = _apply_stratified_subset(X, y, max_samples)
    used_sample_size = len(y)

    dataset_info = {
        "source": source,
        "full_dataset_size": int(full_dataset_size),
        "used_sample_size": int(used_sample_size),
        "class_distribution": _class_distribution(y),
        "max_samples": max_samples,
        "normalized": True,
        "resized": False,
        "image_shape": tuple(X.shape[1:]),
    }

    if verbose:
        print(f"Dataset source: {source}")
        print(f"Full dataset size: {full_dataset_size}")
        if max_samples is None:
            print(f"Images actually used: {used_sample_size} (whole dataset)")
        else:
            print(f"Images actually used: {used_sample_size} (stratified subset)")
        print(f"Dataset shape: X={X.shape}, y={y.shape}")
        print("Images resized: No, PlanesNet images are already 20x20 RGB.")
        print("Images normalized: Yes, pixel values are float32 in [0, 1].")
        print_class_distribution(y)

    return X, y, dataset_info


def create_splits(X, y):
    """
    Create stratified 70/15/15 train/validation/test splits.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=config.TRAIN_SIZE,
        stratify=y,
        random_state=config.RANDOM_SEED,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        stratify=y_temp,
        random_state=config.RANDOM_SEED,
    )

    print("Train/validation/test split sizes")
    print(f"  Train: {len(y_train)}")
    print(f"  Validation: {len(y_val)}")
    print(f"  Test: {len(y_test)}")
    print_class_distribution(y_train, "Train class distribution")
    print_class_distribution(y_val, "Validation class distribution")
    print_class_distribution(y_test, "Test class distribution")

    return X_train, X_val, X_test, y_train, y_val, y_test

