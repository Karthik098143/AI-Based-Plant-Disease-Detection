"""Image preprocessing, leaf quality heuristics, and dataset splitting utilities."""

import os
from typing import List, Tuple
import cv2
import numpy as np
from PIL import Image


IMAGE_SIZE = (224, 224)


def preprocess_image_for_mobilenet(image_path: str, target_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Load, resize to 224x224 RGB, and normalize pixels to [-1, 1] for MobileNetV2."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        resized = rgb_img.resize(target_size, Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)

    # MobileNetV2 standard preprocessing: scale [0, 255] -> [-1.0, 1.0]
    normalized = (arr / 127.5) - 1.0
    return np.expand_dims(normalized, axis=0)


def preprocess_image_for_onnx(image_path: str, crop_size: int = 224, shortest_edge: int = 256) -> np.ndarray:
    """Preprocess image to NCHW float32 [-1, 1] matching HuggingFace MobileNetV2FeatureExtractor."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        w, h = rgb_img.size
        if w < h:
            new_w = shortest_edge
            new_h = int(round(h * (shortest_edge / float(w))))
        else:
            new_h = shortest_edge
            new_w = int(round(w * (shortest_edge / float(h))))
        resized = rgb_img.resize((new_w, new_h), Image.Resampling.BILINEAR)

        left = max(0, (new_w - crop_size) // 2)
        top = max(0, (new_h - crop_size) // 2)
        cropped = resized.crop((left, top, left + crop_size, top + crop_size))
        arr = np.asarray(cropped, dtype=np.float32)

    # Rescale [0, 255] -> [0, 1], then normalize mean=0.5, std=0.5 -> [-1, 1]
    normalized = (arr / 127.5) - 1.0
    chw = np.transpose(normalized, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def preprocess_image_for_imagenet_onnx(image_path: str, size: int = 224) -> np.ndarray:
    """Preprocess image to NCHW float32 using ImageNet mean/std for CropGuard ResNet50 ONNX."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    with Image.open(image_path) as img:
        resized = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = (np.asarray(resized, dtype=np.float32) / 255.0 - mean) / std
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def check_leaf_visual_heuristics(image_path: str) -> dict:
    """Evaluate basic OpenCV visual quality metrics (blur, brightness, foliage color ratio).

    Returns a dictionary with heuristic flags that complement model confidence
    to help catch blank, pitch-black, or non-foliage uploads.
    """
    bgr = cv2.imread(image_path)
    if bgr is None:
        return {"valid": False, "reason": "Unreadable image file."}

    resized = cv2.resize(bgr, IMAGE_SIZE)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Measure sharpness via Laplacian variance
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    std_brightness = float(np.std(gray))

    # Measure plant/foliage hues (green, yellow-green, olive/brown lesion tones)
    # OpenCV Hue range is 0..179; green/yellow-green/brownish foliage roughly spans 12..95
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    foliage_mask = (hue >= 10) & (hue <= 98) & (sat >= 25) & (val >= 25)
    foliage_ratio = float(np.mean(foliage_mask))

    max_channel_std = float(np.max(np.std(resized, axis=(0, 1))))
    is_blank = max_channel_std < 5.0 or mean_brightness < 8.0 or mean_brightness > 252.0
    is_very_blurry = lap_var < 15.0
    low_foliage_signal = foliage_ratio < 0.08

    return {
        "valid": not is_blank,
        "blur_score": round(lap_var, 2),
        "mean_brightness": round(mean_brightness, 2),
        "foliage_ratio": round(foliage_ratio, 4),
        "is_blank": is_blank,
        "is_very_blurry": is_very_blurry,
        "low_foliage_signal": low_foliage_signal,
    }


def discover_image_dataset(dataset_dir: str) -> Tuple[List[str], List[int], List[str]]:
    """Scan a PlantVillage-style folder-per-class directory into file paths and integer labels."""
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}. "
            "Place PlantVillage class folders inside ml/dataset/ before training."
        )

    valid_exts = {".jpg", ".jpeg", ".png"}
    class_names = sorted(
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d)) and not d.startswith(".")
    )
    if len(class_names) < 2:
        raise ValueError(
            f"Expected at least 2 class folders inside '{dataset_dir}', found {len(class_names)}."
        )

    file_paths: List[str] = []
    labels: List[int] = []
    for idx, cls_name in enumerate(class_names):
        cls_dir = os.path.join(dataset_dir, cls_name)
        for fname in sorted(os.listdir(cls_dir)):
            ext = os.path.splitext(fname)[1].lower()
            if ext in valid_exts:
                file_paths.append(os.path.join(cls_dir, fname))
                labels.append(idx)

    if not file_paths:
        raise ValueError(f"No JPG/PNG images found under '{dataset_dir}'.")

    return file_paths, labels, class_names


def parse_class_label(class_label: str) -> Tuple[str, str]:
    """Convert PlantVillage class folder name into human-readable (plant_name, disease_name)."""
    if "___" in class_label:
        raw_plant, raw_disease = class_label.split("___", 1)
    else:
        raw_plant, raw_disease = "Unknown Plant", class_label

    plant_clean = (
        raw_plant.replace("_(maize)", "")
        .replace(",_bell", " Bell")
        .replace("_", " ")
        .strip()
    )
    disease_clean = raw_disease.replace("_", " ").strip()
    if disease_clean.lower() == "healthy":
        disease_clean = f"Healthy {plant_clean} Leaf"
    return plant_clean, disease_clean
