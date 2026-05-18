from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve

from src import config


def _ensure_parent(output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _label_name(label):
    return config.CLASS_NAMES[int(label)]


def plot_class_distribution(y, output_path, title="Class distribution"):
    output_path = _ensure_parent(output_path)
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=2)
    labels = [config.CLASS_NAMES[0], config.CLASS_NAMES[1]]

    plt.figure(figsize=(6, 4))
    bars = plt.bar(labels, counts, color=["#4c78a8", "#f58518"])
    plt.title(title)
    plt.ylabel("Images")
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(int(count)),
                 ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_example_images(X, y, output_path, n_per_class=8):
    output_path = _ensure_parent(output_path)
    y = np.asarray(y)
    rows = 2
    cols = n_per_class
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9))

    for row, label in enumerate([0, 1]):
        indices = np.where(y == label)[0][:n_per_class]
        for col in range(cols):
            axis = axes[row, col]
            axis.axis("off")
            if col < len(indices):
                axis.imshow(X[indices[col]])
                axis.set_title(_label_name(label), fontsize=9)

    fig.suptitle("Example PlanesNet images", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, output_path, title="Confusion matrix"):
    output_path = _ensure_parent(output_path)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.colorbar()
    tick_labels = [config.CLASS_NAMES[0], config.CLASS_NAMES[1]]
    plt.xticks([0, 1], tick_labels)
    plt.yticks([0, 1], tick_labels)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    max_value = cm.max() if cm.size else 0
    threshold = max_value / 2.0
    for row in range(2):
        for col in range(2):
            color = "white" if cm[row, col] > threshold else "black"
            plt.text(col, row, str(cm[row, col]), ha="center", va="center", color=color)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_roc_curve(y_true, y_score, output_path, title="ROC curve"):
    output_path = _ensure_parent(output_path)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}", color="#4c78a8")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_cnn_training_curves(history, output_path):
    output_path = _ensure_parent(output_path)
    history_dict = history.history if hasattr(history, "history") else history

    epochs = range(1, len(history_dict.get("loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, history_dict.get("accuracy", []), label="train")
    axes[0].plot(epochs, history_dict.get("val_accuracy", []), label="validation")
    axes[0].set_title("CNN accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs, history_dict.get("loss", []), label="train")
    axes[1].plot(epochs, history_dict.get("val_loss", []), label="validation")
    axes[1].set_title("CNN loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_hard_cases(X, y_true, y_pred, y_score, output_path, title="Hard cases", max_per_group=8):
    output_path = _ensure_parent(output_path)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_score = np.asarray(y_score)

    false_negatives = np.where((y_true == 1) & (y_pred == 0))[0]
    false_positives = np.where((y_true == 0) & (y_pred == 1))[0]

    false_negatives = false_negatives[np.argsort(y_score[false_negatives])][:max_per_group]
    false_positives = false_positives[np.argsort(-y_score[false_positives])][:max_per_group]

    rows = 2
    cols = max_per_group
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 2.2))
    groups = [
        ("False negatives", false_negatives),
        ("False positives", false_positives),
    ]

    for row, (group_name, indices) in enumerate(groups):
        for col in range(cols):
            axis = axes[row, col]
            axis.axis("off")
            if col == 0:
                axis.set_ylabel(group_name, fontsize=9)
            if col < len(indices):
                idx = indices[col]
                axis.imshow(X[idx])
                axis.set_title(
                    f"T:{_label_name(y_true[idx])}\nP:{_label_name(y_pred[idx])}\nS:{y_score[idx]:.2f}",
                    fontsize=8,
                )
            elif col == 0:
                axis.text(0.5, 0.5, "None", ha="center", va="center", fontsize=9)

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_random_test_predictions(X, y_true, y_score, y_pred, output_path, title, max_images=10):
    output_path = _ensure_parent(output_path)
    count = min(max_images, len(y_true))
    cols = 5
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.3))
    axes = np.asarray(axes).reshape(-1)

    for axis in axes:
        axis.axis("off")

    for idx in range(count):
        axes[idx].imshow(X[idx])
        axes[idx].set_title(
            f"T:{_label_name(y_true[idx])}\nP:{_label_name(y_pred[idx])}\nProb:{y_score[idx]:.2f}",
            fontsize=8,
        )

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_demo_predictions(
    X,
    y_true,
    cnn_prob,
    cnn_pred,
    classical_prob,
    classical_pred,
    output_path,
):
    output_path = _ensure_parent(output_path)
    count = len(y_true)
    cols = 5
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.7))
    axes = np.asarray(axes).reshape(-1)

    for axis in axes:
        axis.axis("off")

    for idx in range(count):
        axes[idx].imshow(X[idx])
        axes[idx].set_title(
            f"True: {_label_name(y_true[idx])}\n"
            f"CNN: {_label_name(cnn_pred[idx])} ({cnn_prob[idx]:.2f})\n"
            f"RF: {_label_name(classical_pred[idx])} ({classical_prob[idx]:.2f})",
            fontsize=8,
        )

    fig.suptitle("Demo predictions", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
