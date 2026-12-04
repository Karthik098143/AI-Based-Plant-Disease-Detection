"""Evaluate trained MobileNetV2 model on held-out test set with full metrics."""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import tensorflow as tf

from config import Config
from ml.preprocess import discover_image_dataset
from ml.train import build_tf_dataset


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: str) -> None:
    """Render and save a clean confusion matrix PNG."""
    n = len(class_names)
    fig_size = max(8, min(20, int(n * 0.55)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_labels = [c.replace("___", "\n") for c in class_names]
    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=short_labels,
        yticklabels=short_labels,
        ylabel="Actual Class",
        xlabel="Predicted Class",
        title="Plant Disease Classification Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=7.5)
    plt.setp(ax.get_yticklabels(), fontsize=7.5)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_model(dataset_dir: str | None = None, batch_size: int = 32) -> dict:
    """Run evaluation on split_manifest.json test split or provided dataset directory."""
    if not os.path.exists(Config.MODEL_PATH) or not os.path.exists(Config.CLASS_INDEX_PATH):
        raise FileNotFoundError(
            "Trained model or class_indices.json not found. Run `python ml/train.py` first."
        )

    with open(Config.CLASS_INDEX_PATH, "r", encoding="utf-8") as f:
        idx_map = json.load(f)
    class_names = [idx_map[str(i)] for i in range(len(idx_map))]

    manifest_path = os.path.join(Config.MODEL_DIR, "split_manifest.json")
    if dataset_dir:
        test_paths, test_labels, discovered_classes = discover_image_dataset(dataset_dir)
        label_to_model_idx = {name: i for i, name in enumerate(class_names)}
        filtered = [
            (p, label_to_model_idx[discovered_classes[lbl]])
            for p, lbl in zip(test_paths, test_labels)
            if discovered_classes[lbl] in label_to_model_idx
        ]
        test_paths = [p for p, _ in filtered]
        test_labels = [lbl for _, lbl in filtered]
    elif os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        test_paths = manifest["test_paths"]
        test_labels = manifest["test_labels"]
    else:
        raise FileNotFoundError(
            "No split_manifest.json found and --dataset-dir was not supplied."
        )

    model = tf.keras.models.load_model(Config.MODEL_PATH)
    test_ds = build_tf_dataset(test_paths, test_labels, batch_size=batch_size, shuffle=False)
    probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = np.asarray(test_labels)

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    present_labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    present_names = [class_names[i] for i in present_labels]

    report_text = classification_report(
        y_true,
        y_pred,
        labels=present_labels,
        target_names=present_names,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=present_labels,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    cm_path = os.path.join(Config.MODEL_DIR, "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path)

    metrics_payload = {
        "test_samples": int(len(y_true)),
        "num_classes": len(class_names),
        "accuracy": round(acc, 4),
        "precision_weighted": round(float(prec), 4),
        "recall_weighted": round(float(rec), 4),
        "f1_weighted": round(float(f1), 4),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }
    with open(Config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\n=== Evaluation Results ===")
    print(f"Test Samples : {len(y_true)}")
    print(f"Accuracy     : {acc:.4f}")
    print(f"Precision    : {prec:.4f}")
    print(f"Recall       : {rec:.4f}")
    print(f"F1-Score     : {f1:.4f}")
    print("\nClassification Report:\n")
    print(report_text)
    print(f"[OK] Saved metrics to {Config.METRICS_PATH}")
    print(f"[OK] Saved confusion matrix to {cm_path}")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained MobileNetV2 model")
    parser.add_argument("--dataset-dir", default=None, help="Optional evaluation dataset path")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    evaluate_model(dataset_dir=args.dataset_dir, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
