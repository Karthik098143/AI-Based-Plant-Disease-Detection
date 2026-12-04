"""MobileNetV2 Transfer Learning Training Pipeline for Plant Disease Classification."""

import argparse
import json
import os
import sys
from typing import List, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf

from config import Config
from ml.preprocess import IMAGE_SIZE, discover_image_dataset


AUTOTUNE = tf.data.AUTOTUNE


def _load_and_preprocess(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read image file, decode, resize to 224x224, and normalize to [-1, 1]."""
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMAGE_SIZE)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(img, tf.float32))
    return img, label


def build_tf_dataset(
    paths: List[str],
    labels: List[int],
    batch_size: int,
    shuffle: bool = False,
) -> tf.data.Dataset:
    """Create a prefetched tf.data.Dataset pipeline."""
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 4096), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(_load_and_preprocess, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds


def build_mobilenetv2_model(num_classes: int, use_augmentation: bool = True) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Construct MobileNetV2 transfer learning model with augmentation and classification head."""
    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name="leaf_image")
    x = inputs
    if use_augmentation:
        augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal_and_vertical"),
                tf.keras.layers.RandomRotation(0.12),
                tf.keras.layers.RandomZoom(0.12),
                tf.keras.layers.RandomContrast(0.10),
            ],
            name="data_augmentation",
        )
        x = augmentation(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name="AgroVision_MobileNetV2")
    return model, base_model


def save_training_curves(history_dict: dict, out_path: str) -> None:
    """Plot and save accuracy and loss training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history_dict.get("accuracy", []), label="Train Accuracy")
    axes[0].plot(history_dict.get("val_accuracy", []), label="Val Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history_dict.get("loss", []), label="Train Loss")
    axes[1].plot(history_dict.get("val_loss", []), label="Val Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_pipeline(
    dataset_dir: str,
    epochs: int = 12,
    fine_tune_epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
) -> None:
    """Execute end-to-end stratified split, training, optional fine-tuning, and artifact export."""
    tf.keras.utils.set_random_seed(42)

    file_paths, labels, class_names = discover_image_dataset(dataset_dir)
    num_classes = len(class_names)
    print(f"[INFO] Discovered {len(file_paths)} images across {num_classes} classes.")

    # Stratified split: 70% train, 15% val, 15% test
    x_train, x_temp, y_train, y_temp = train_test_split(
        file_paths, labels, test_size=0.30, stratify=labels, random_state=42
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    print(f"[INFO] Split sizes -> Train: {len(x_train)}, Val: {len(x_val)}, Test: {len(x_test)}")

    os.makedirs(Config.MODEL_DIR, exist_ok=True)
    with open(Config.CLASS_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump({str(i): name for i, name in enumerate(class_names)}, f, indent=2)

    manifest_path = os.path.join(Config.MODEL_DIR, "split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_dir": os.path.abspath(dataset_dir),
                "class_names": class_names,
                "train_count": len(x_train),
                "val_count": len(x_val),
                "test_paths": x_test,
                "test_labels": y_test,
            },
            f,
            indent=2,
        )

    train_ds = build_tf_dataset(x_train, y_train, batch_size=batch_size, shuffle=True)
    val_ds = build_tf_dataset(x_val, y_val, batch_size=batch_size, shuffle=False)

    model, base_model = build_mobilenetv2_model(num_classes=num_classes, use_augmentation=True)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            Config.MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("[INFO] Phase 1: Training MobileNetV2 classification head...")
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    combined_history = {k: list(v) for k, v in h1.history.items()}

    if fine_tune_epochs > 0:
        print("[INFO] Phase 2: Fine-tuning top 30 MobileNetV2 layers...")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs, callbacks=callbacks)
        for k, v in h2.history.items():
            combined_history.setdefault(k, []).extend(list(v))

    model.save(Config.MODEL_PATH)
    history_path = os.path.join(Config.MODEL_DIR, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(combined_history, f, indent=2)

    save_training_curves(
        combined_history, os.path.join(Config.MODEL_DIR, "training_curves.png")
    )
    print(f"[OK] Saved trained model to {Config.MODEL_PATH}")
    print("[NEXT] Run `python ml/evaluate.py` to generate test metrics and confusion matrix.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 Plant Disease Classifier")
    parser.add_argument(
        "--dataset-dir",
        default=os.path.join(Config.ML_DIR, "dataset"),
        help="Path to PlantVillage class-folder dataset directory",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Phase 1 training epochs")
    parser.add_argument("--fine-tune-epochs", type=int, default=5, help="Phase 2 fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial Adam learning rate")
    args = parser.parse_args()

    if not os.path.isdir(args.dataset_dir) or len(os.listdir(args.dataset_dir)) == 0:
        print("=" * 72)
        print("SETUP REQUIRED: PlantVillage Dataset Not Found")
        print("=" * 72)
        print(f"Expected class directories inside: {os.path.abspath(args.dataset_dir)}")
        print("\nHow to prepare the dataset:")
        print("1. Download the PlantVillage dataset (color images) from Kaggle or GitHub:")
        print("   https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
        print("2. Extract the class folders (e.g. Tomato___Early_blight, Potato___Late_blight, ...)")
        print(f"   directly into: {os.path.abspath(args.dataset_dir)}")
        print("3. Re-run training:")
        print("   python ml/train.py --epochs 12 --fine-tune-epochs 5")
        sys.exit(1)

    train_pipeline(
        dataset_dir=args.dataset_dir,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )


if __name__ == "__main__":
    main()
