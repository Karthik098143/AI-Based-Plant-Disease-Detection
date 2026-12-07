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


def preprocess_image_for_imagenet_onnx(
    image_path: str, size: int = 224, use_bicubic: bool = False
) -> np.ndarray:
    """Preprocess image to NCHW float32 using ImageNet mean/std for ResNet50/DINOv2/PlantNet/SegFormer ONNX."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    resample = Image.Resampling.BICUBIC if use_bicubic else Image.Resampling.BILINEAR
    with Image.open(image_path) as img:
        resized = img.convert("RGB").resize((size, size), resample)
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


def _measure_lesion_morphology(
    fg_mask: np.ndarray,
    yellow_mask: np.ndarray,
    brown_mask: np.ndarray,
    size: int = 224,
) -> dict:
    """Measure discrete spot count, halo adjacency, and marginal vs central lesion distribution."""
    brown_u8 = brown_mask.astype(np.uint8) * 255
    kernel_open = np.ones((3, 3), np.uint8)
    brown_clean = cv2.morphologyEx(brown_u8, cv2.MORPH_OPEN, kernel_open)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(brown_clean)
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 6]
    spot_count = len(areas)
    max_spot_px = max(areas) if areas else 0
    median_spot_px = round(float(np.median(areas)), 1) if areas else 0.0

    # Measure yellow halo pixels directly surrounding brown lesions
    halo_ring = cv2.dilate(brown_clean, np.ones((9, 9), np.uint8), iterations=1) & (~brown_clean)
    ring_pixels = int(np.sum(halo_ring > 0))
    halo_yellow = int(np.sum((halo_ring > 0) & yellow_mask))
    halo_ratio = round(float(halo_yellow / ring_pixels), 3) if ring_pixels > 0 else 0.0

    # Compare outer lamina / margins vs inner leaf blade
    yy, xx = np.ogrid[:size, :size]
    center = size / 2.0
    dist = np.sqrt(((xx - center) / center) ** 2 + ((yy - center) / center) ** 2)
    outer_mask = fg_mask & (dist >= 0.55)
    inner_mask = fg_mask & (dist < 0.55)
    lesion_union = brown_mask | yellow_mask
    outer_lesion_pct = round(float(np.sum(lesion_union & outer_mask)) / (int(np.sum(outer_mask)) or 1) * 100.0, 1)
    inner_lesion_pct = round(float(np.sum(lesion_union & inner_mask)) / (int(np.sum(inner_mask)) or 1) * 100.0, 1)

    return {
        "spot_count": spot_count,
        "max_spot_px": max_spot_px,
        "median_spot_px": median_spot_px,
        "halo_ratio": halo_ratio,
        "outer_lesion_pct": outer_lesion_pct,
        "inner_lesion_pct": inner_lesion_pct,
    }


def analyze_leaf_visual_pathology(
    image_path: str, botanical_context: dict | None = None
) -> dict:
    """Measure OpenCV HSV + lesion morphology and synthesize plant- and pattern-specific pathology.

    When `botanical_context` is supplied (detected plant/species, SegFormer lesion label,
    or live Wikipedia/DuckDuckGo pathology text), findings are grounded specifically in that
    host + visual pattern rather than generic fallback boilerplate.
    """
    bgr = cv2.imread(image_path)
    if bgr is None:
        return {}

    resized = cv2.resize(bgr, IMAGE_SIZE)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    fg_mask = (v >= 20) & ((s >= 18) | (v <= 220))
    fg_count = int(np.sum(fg_mask)) or 1

    green_mask = fg_mask & (h >= 36) & (h <= 88) & (s >= 30) & (v >= 35)
    yellow_mask = fg_mask & (h >= 18) & (h < 36) & (s >= 38) & (v >= 80)
    brown_mask = fg_mask & (
        ((h >= 4) & (h <= 25) & (s >= 25) & (v >= 20) & (v < 155))
        | ((s >= 20) & (v >= 18) & (v < 65))
    )
    white_mildew_mask = fg_mask & (s < 28) & (v >= 175) & (v <= 242)

    green_pct = round(float(np.sum(green_mask) / fg_count) * 100.0, 1)
    yellow_pct = round(float(np.sum(yellow_mask) / fg_count) * 100.0, 1)
    brown_pct = round(float(np.sum(brown_mask) / fg_count) * 100.0, 1)
    white_pct = round(float(np.sum(white_mildew_mask) / fg_count) * 100.0, 1)

    morph = _measure_lesion_morphology(fg_mask, yellow_mask, brown_mask, IMAGE_SIZE[0])
    spot_count = morph["spot_count"]
    max_spot_px = morph["max_spot_px"]
    halo_ratio = morph["halo_ratio"]
    outer_pct = morph["outer_lesion_pct"]
    inner_pct = morph["inner_lesion_pct"]

    has_chlorosis = yellow_pct >= 8.0
    has_necrosis = brown_pct >= 5.0
    has_powdery = white_pct >= 10.0 and green_pct >= 15.0
    is_coalescing_blight = has_necrosis and max_spot_px >= 1400
    is_discrete_spotted = has_necrosis and spot_count >= 12
    has_haloed_spots = is_discrete_spotted and halo_ratio >= 0.25 and has_chlorosis
    is_marginal_scorch = (has_chlorosis or has_necrosis) and (outer_pct >= inner_pct + 10.0)
    is_pure_interveinal = has_chlorosis and (brown_pct < 5.0 or spot_count < 8) and green_pct >= 15.0

    ctx = botanical_context or {}
    host_name = (ctx.get("detected_plant") or "").strip()
    species_name = (ctx.get("detected_species") or "").strip()
    sf_label = (ctx.get("segformer_label") or "").strip()
    live_summary = (ctx.get("live_summary") or "").strip()
    live_title = (ctx.get("live_title") or "").strip()
    live_url = (ctx.get("live_url") or "").strip()

    host_phrase = (
        f"{host_name} ({species_name})"
        if host_name and species_name and species_name.lower() not in host_name.lower()
        else (host_name or "this leaf sample")
    )

    # Determine morphological syndrome label for honest downstream guidance
    if has_powdery:
        syndrome = "powdery mildew"
        zone_note = f"white/ashy surface colonization ({white_pct}%)"
    elif has_haloed_spots and not is_coalescing_blight:
        syndrome = "haloed fungal leaf spot"
        zone_note = (
            f"{spot_count} discrete dark necrotic lesions ({brown_pct}%) ringed by yellow halos "
            f"(halo index {int(halo_ratio * 100)}%, {yellow_pct}% chlorosis)"
        )
    elif is_coalescing_blight:
        syndrome = "spreading foliar blight / blotch"
        zone_note = (
            f"coalescing dark necrotic blotches up to {max_spot_px}px ({brown_pct}% necrotic, "
            f"{spot_count} distinct regions) with {yellow_pct}% bordering yellowing"
        )
    elif is_discrete_spotted:
        syndrome = "discrete foliar leaf spot"
        zone_note = f"{spot_count} discrete brown/black lesions ({brown_pct}%) across leaf tissue"
    elif is_pure_interveinal:
        syndrome = "interveinal chlorosis"
        zone_note = f"diffuse yellowing ({yellow_pct}%) between retained green veins ({green_pct}%)"
    elif has_chlorosis or has_necrosis:
        syndrome = "mixed foliar stress / scorch"
        zone_note = f"{yellow_pct}% yellowing and {brown_pct}% dark tissue damage"
    else:
        syndrome = "healthy / low lesion burden"
        zone_note = f"predominantly intact green chlorophyll ({green_pct}%)"

    spatial_note = (
        f"Damage is concentrated along outer margins/tips ({outer_pct}% outer vs {inner_pct}% inner blade)."
        if is_marginal_scorch
        else (
            f"Lesions concentrate across central/interior lamina ({inner_pct}% inner vs {outer_pct}% outer)."
            if inner_pct >= outer_pct + 10.0 and (has_necrosis or has_chlorosis)
            else f"Discoloration is distributed across both outer ({outer_pct}%) and inner ({inner_pct}%) zones."
        )
    )

    # Description grounded in host identity + real morphology + live summary if present
    description = f"Visual morphology on {host_phrase} detected {zone_note}. {spatial_note} "
    if sf_label:
        description += f"Pixel segmentation additionally aligned surface lesions with '{sf_label}'. "
    if live_summary:
        description += f"Real-time pathology reference ({live_title or 'Live Web'}): {live_summary[:340].rstrip()}..."
    elif has_necrosis or has_chlorosis or has_powdery:
        description += (
            f"These spatial and color metrics match {syndrome} symptoms rather than uniform background variation."
        )
    else:
        description += "No severe necrotic spotting or chlorosis dominates the leaf blade."

    symptoms = []
    if is_discrete_spotted:
        symptoms.append(
            f"{spot_count} discrete necrotic spots measured ({brown_pct}% dark area, largest lesion {max_spot_px} px)."
        )
    elif has_necrosis:
        symptoms.append(f"Dark brown/black necrotic tissue patches spanning {brown_pct}% of the foliage.")
    if has_haloed_spots:
        symptoms.append(
            f"Distinct yellow chlorotic halos bordering necrotic lesions (halo overlap {int(halo_ratio * 100)}%)."
        )
    elif has_chlorosis:
        symptoms.append(f"Leaf chlorosis / yellowing across ~{yellow_pct}% of the imaged leaf surface.")
    if has_powdery:
        symptoms.append(f"Pale whitish surface coating (~{white_pct}%), characteristic of powdery mildew.")
    symptoms.append(spatial_note)
    if green_pct >= 15.0:
        symptoms.append(f"Retained green photosynthetic lamina measured at {green_pct}%.")

    causes = []
    if has_powdery:
        causes.append(f"Powdery mildew fungal infection on {host_name or 'host foliage'} under humid nights and shade.")
    if has_haloed_spots or is_discrete_spotted:
        causes.append(
            f"Fungal or bacterial leaf spot pathogen on {host_name or 'the crop'} (e.g., Alternaria, Cercospora, Septoria, or Black Spot complex) spread by rain-splash."
        )
    if is_coalescing_blight:
        causes.append(
            f"Rapidly expanding foliar blight (oomycete or necrotrophic fungus) triggered by prolonged leaf wetness."
        )
    if is_pure_interveinal:
        causes.append("Magnesium, iron, or nitrogen deficiency affecting chlorophyll synthesis between veins.")
    if is_marginal_scorch:
        causes.append("Potassium deficiency, salt buildup, or vascular water/heat stress along leaf edges.")
    if not causes:
        causes.append("Minimal physiological stress or early environmental fluctuation.")

    if live_summary and host_name:
        possible_id = (
            f"{host_name} — Visual {syndrome} pattern (see real-time guide: {live_title or host_name}). "
            "Field inspection or crop-specific confirmation is recommended."
        )
    elif sf_label and (has_necrosis or has_powdery):
        possible_id = (
            f"Morphological match on {host_phrase}: {syndrome} (visual similarity to {sf_label})."
        )
    elif has_haloed_spots or is_coalescing_blight or is_discrete_spotted:
        chlor_note = f" and {yellow_pct}% chlorosis" if has_chlorosis else ""
        possible_id = (
            f"{syndrome.capitalize()}{chlor_note} on {host_phrase} — "
            f"{spot_count} necrotic lesions detected with {brown_pct}% blight/spot coverage."
        )
    elif is_pure_interveinal:
        possible_id = (
            f"Interveinal chlorosis on {host_phrase} — consistent with Mg/Fe nutrient imbalance or early root/viral stress."
        )
    elif has_powdery:
        possible_id = f"Powdery mildew-like surface colonization on {host_phrase}."
    else:
        possible_id = f"Predominantly healthy {host_phrase} foliage with low visible lesion burden."

    impact = (
        f"If {syndrome} progresses on {host_name or 'the plant'}, expanding necrosis and chlorosis will "
        "lower photosynthetic capacity, trigger premature defoliation, and reduce harvest quality."
        if (has_chlorosis or has_necrosis or has_powdery)
        else "Minimal immediate impact detected; maintain balanced irrigation, nutrition, and weekly scouting."
    )

    care_steps = []
    if has_necrosis or has_haloed_spots or is_coalescing_blight:
        care_steps.append(
            f"Immediately prune and bag the {spot_count or 'affected'} spotted/blighted leaves—do not compost infected debris."
        )
        care_steps.append("Switch to early-morning root-zone watering and eliminate overhead splashing.")
    if has_powdery:
        care_steps.append("Prune dense shoots for sunlight penetration and apply sulfur or potassium bicarbonate per label if spreading.")
    if is_pure_interveinal or is_marginal_scorch:
        care_steps.append("Test soil pH, EC, and Mg/K/Fe levels before applying targeted foliar or root nutrition.")
    care_steps.append(
        f"Verify severe spread on {host_name or 'your crop'} with a local agronomist before spraying crop-specific fungicides or bactericides."
    )

    return {
        "metrics": {
            "green_pct": green_pct,
            "yellow_pct": yellow_pct,
            "brown_pct": brown_pct,
            "white_pct": white_pct,
            "spot_count": spot_count,
            "max_spot_px": max_spot_px,
            "halo_ratio": halo_ratio,
        },
        "syndrome": syndrome,
        "host_phrase": host_phrase,
        "live_title": live_title,
        "live_url": live_url,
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
