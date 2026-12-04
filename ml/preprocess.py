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


def analyze_leaf_visual_pathology(image_path: str) -> dict:
    """Measure real OpenCV HSV/RGB leaf health, chlorosis, necrosis, and mildew indicators
    directly from the uploaded image and build an honest, pixel-grounded visual assessment.
    """
    bgr = cv2.imread(image_path)
    if bgr is None:
        return {}

    resized = cv2.resize(bgr, IMAGE_SIZE)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Focus pixel percentages on foreground leaf-like / colored pixels (exclude pure white/black bg)
    fg_mask = (v >= 20) & ((s >= 18) | (v <= 220))
    fg_count = int(np.sum(fg_mask)) or 1

    # Healthy green chlorophyll area (Hue 36..88, moderate+ saturation)
    green_mask = fg_mask & (h >= 36) & (h <= 88) & (s >= 30) & (v >= 35)
    # Yellowing / chlorosis (Hue 18..35, bright yellow-green to yellow)
    yellow_mask = fg_mask & (h >= 18) & (h < 36) & (s >= 38) & (v >= 80)
    # Brown / dark necrotic spots & edge drying (Hue 4..24 low/mid value, or dark spots within foliage)
    brown_mask = fg_mask & (
        ((h >= 4) & (h <= 25) & (s >= 25) & (v >= 20) & (v < 155))
        | ((s >= 20) & (v >= 18) & (v < 65))
    )
    # Pale / whitish powdery coating (low saturation, high brightness on leaf)
    white_mildew_mask = fg_mask & (s < 28) & (v >= 175) & (v <= 242)

    green_pct = round(float(np.sum(green_mask) / fg_count) * 100.0, 1)
    yellow_pct = round(float(np.sum(yellow_mask) / fg_count) * 100.0, 1)
    brown_pct = round(float(np.sum(brown_mask) / fg_count) * 100.0, 1)
    white_pct = round(float(np.sum(white_mildew_mask) / fg_count) * 100.0, 1)

    has_chlorosis = yellow_pct >= 8.0
    has_necrosis = brown_pct >= 5.0
    has_interveinal = has_chlorosis and green_pct >= 12.0
    has_powdery = white_pct >= 10.0 and green_pct >= 15.0

    # Construct real visual description & symptoms strictly from measured pixel evidence
    observed_traits = []
    if has_chlorosis:
        observed_traits.append(f"leaf yellowing / chlorosis ({yellow_pct}%)")
    if has_necrosis:
        observed_traits.append(f"brown and dark necrotic patches ({brown_pct}%)")
    if has_powdery:
        observed_traits.append(f"pale whitish surface patches ({white_pct}%)")
    if green_pct >= 15.0:
        observed_traits.append(f"retained green veins / lamina ({green_pct}%)")

    if not observed_traits:
        observed_traits.append(f"foliage surface variation (green {green_pct}%, lesion tones {round(yellow_pct + brown_pct, 1)}%)")

    if has_chlorosis or has_necrosis or has_powdery:
        description = (
            f"Visual image analysis detected {', '.join(observed_traits)}. "
            + (
                "The pattern of retained green tissue/veins contrasted against yellowing areas and dark patches "
                if has_interveinal
                else "These surface discolorations and lesions "
            )
            + "indicates the plant may be experiencing a foliar pathogen infection, pest stress, or nutrient deficiency."
        )
    else:
        description = (
            f"Visual image analysis shows predominantly green foliage ({green_pct}%) with minimal yellowing "
            f"({yellow_pct}%) or dark necrotic spotting ({brown_pct}%). No severe visual stress markers dominate the leaf blade."
        )

    symptoms = []
    if has_chlorosis:
        symptoms.append(f"Yellowing of leaf tissue (chlorosis measured across ~{yellow_pct}% of leaf area).")
    if has_necrosis:
        symptoms.append(f"Brown and dark necrotic spots or patches on leaf surfaces (~{brown_pct}%).")
    if has_interveinal:
        symptoms.append("Green veins contrasting with surrounding yellowed interveinal areas.")
    if has_necrosis or has_chlorosis:
        symptoms.append("Potential drying, curling, or stress along affected leaf margins.")
    if has_powdery:
        symptoms.append(f"Pale or whitish surface discoloration (~{white_pct}%), consistent with powdery mildew or residue.")
    if not symptoms:
        symptoms.append(f"Mostly uniform green leaf lamina ({green_pct}%) with low visible lesion coverage.")
    symptoms.append("Reduced photosynthetic efficiency if symptoms expand across upper canopy leaves.")

    causes = []
    if has_necrosis:
        causes.append("Fungal or bacterial leaf spot / blight infection.")
    if has_interveinal:
        causes.append("Magnesium, iron, or potassium nutrient deficiency (interveinal chlorosis).")
    if has_chlorosis or has_necrosis:
        causes.append("Poor soil nutrient availability or pH imbalance.")
        causes.append("Irregular watering, root waterlogging, or drought stress.")
    if has_powdery:
        causes.append("Powdery mildew fungus favored by humid nights and shaded airflow.")
    if not causes:
        causes.append("Mild environmental variation or early-stage physiological stress.")

    if has_interveinal and has_necrosis:
        possible_id = (
            "Interveinal chlorosis with leaf necrosis—potentially associated with magnesium/potassium deficiency "
            "or fungal leaf spot. The exact cause cannot be confirmed from a single image alone."
        )
    elif has_necrosis and not has_chlorosis:
        possible_id = (
            "Foliar necrotic spotting/lesions—commonly associated with fungal leaf spot, anthracnose, or early blight. "
            "Exact pathogen confirmation requires crop context or lab inspection."
        )
    elif has_chlorosis:
        possible_id = (
            "Foliar chlorosis (yellowing)—often linked to nitrogen/magnesium/iron deficiency, water stress, "
            "or early viral/vascular stress."
        )
    elif has_powdery:
        possible_id = (
            "Surface pale/powdery discoloration—consistent with powdery mildew or mineral/spray residue."
        )
    else:
        possible_id = (
            "Predominantly healthy green foliage with low visible lesion burden. Continue routine scouting."
        )

    impact = (
        "If the condition spreads, it can reduce chlorophyll photosynthesis, weaken plant vigor, cause premature leaf drop, "
        "and decrease overall crop yield."
        if (has_chlorosis or has_necrosis or has_powdery)
        else "Minimal immediate impact detected; maintain balanced irrigation, nutrition, and weekly field scouting."
    )

    care_steps = [
        "Prune and dispose of heavily spotted or drying older leaves to slow potential fungal spread.",
        "Water consistently at the soil base in the morning; avoid wetting foliage late in the day.",
        "Check soil drainage and pH, and consider a balanced NPK + micronutrient (Mg/K/Fe) soil test if yellowing persists.",
        "Confirm severe or spreading symptoms with a local agricultural extension officer before applying registered fungicides or bactericides.",
    ]

    return {
        "metrics": {
            "green_pct": green_pct,
            "yellow_pct": yellow_pct,
            "brown_pct": brown_pct,
            "white_pct": white_pct,
        },
        "description": description,
        "symptoms": symptoms,
        "causes": causes,
        "possible_identification": possible_id,
        "impact": impact,
        "care_steps": care_steps,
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
