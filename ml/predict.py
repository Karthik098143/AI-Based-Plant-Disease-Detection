"""Model loading and real-time plant disease inference service (Keras + Multi-ONNX)."""

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from flask import current_app
from PIL import Image

from ml.preprocess import (
    analyze_leaf_visual_pathology,
    check_leaf_visual_heuristics,
    parse_class_label,
    preprocess_image_for_imagenet_onnx,
    preprocess_image_for_mobilenet,
    preprocess_image_for_onnx,
)


PLANTNET_SPECIES_TO_CROP = {
    "solanum tuberosum": "Potato",
    "solanum lycopersicum": "Tomato",
    "lycopersicon esculentum": "Tomato",
    "solanum melongena": "Eggplant",
    "prunus persica": "Peach",
    "prunus cerasus": "Cherry",
    "prunus avium": "Cherry",
    "prunus domestica": "Plum",
    "mangifera indica": "Mango",
    "oryza sativa": "Rice",
    "triticum aestivum": "Wheat",
    "triticum durum": "Wheat",
    "zea mays": "Corn",
    "glycine max": "Soybean",
    "arachis hypogaea": "Groundnut",
    "saccharum officinarum": "Sugarcane",
    "allium cepa": "Onion",
    "allium sativum": "Garlic",
    "cucumis sativus": "Cucumber",
    "brassica oleracea": "Cabbage",
    "citrus limon": "Lemon",
    "citrus sinensis": "Orange",
    "ocimum basilicum": "Basil",
    "ocimum tenuiflorum": "Tulsi",
    "azadirachta indica": "Neem",
    "cocos nucifera": "Coconut",
    "carica papaya": "Papaya",
    "psidium guajava": "Guava",
    "punica granatum": "Pomegranate",
    "artocarpus heterophyllus": "Jackfruit",
    "tectona grandis": "Teak",
    "camellia sinensis": "Tea",
    "helianthus annuus": "Sunflower",
    "abelmoschus esculentus": "Okra",
    "daucus carota": "Carrot",
    "zingiber officinale": "Ginger",
    "aloe barbadensis": "Aloe Vera",
    "aloe vera": "Aloe Vera",
}

PLANTNET_GENUS_TO_CROP = {
    "musa": "Banana",
    "rosa": "Rose",
    "malus": "Apple",
    "vitis": "Grape",
    "capsicum": "Pepper Bell",
    "citrus": "Orange",
    "zea": "Corn",
    "oryza": "Rice",
    "triticum": "Wheat",
    "fragaria": "Strawberry",
    "glycine": "Soybean",
    "cucurbita": "Squash",
    "cucumis": "Cucumber",
    "phaseolus": "Bean",
    "coffea": "Coffee",
    "mangifera": "Mango",
    "gossypium": "Cotton",
    "vaccinium": "Blueberry",
    "rubus": "Raspberry",
    "brassica": "Cabbage",
    "hibiscus": "Hibiscus",
    "azadirachta": "Neem",
    "ocimum": "Basil",
    "quercus": "Oak",
    "pinus": "Pine",
    "eucalyptus": "Eucalyptus",
    "ficus": "Banyan",
    "tectona": "Teak",
    "acer": "Maple",
    "bambusa": "Bamboo",
    "psidium": "Guava",
    "carica": "Papaya",
    "punica": "Pomegranate",
    "artocarpus": "Jackfruit",
    "aloe": "Aloe Vera",
    "tagetes": "Marigold",
    "allium": "Onion",
    "daucus": "Carrot",
    "abelmoschus": "Okra",
    "zingiber": "Ginger",
    "camellia": "Tea",
    "helianthus": "Sunflower",
    "solanum": "Solanum",
}

SEGFORMER_TO_DB_LABEL = {
    "apple black rot": "Apple___Black_rot",
    "apple rust": "Apple___Cedar_apple_rust",
    "apple scab": "Apple___Apple_scab",
    "banana anthracnose": "Banana___Sigatoka_leaf_spot",
    "banana black leaf streak": "Banana___Sigatoka_leaf_spot",
    "banana cordana leaf spot": "Banana___Sigatoka_leaf_spot",
    "banana panama disease": "Banana___Panama_wilt",
    "basil downy mildew": "Basil___Downy_mildew",
    "bean rust": "Bean___Rust",
    "bell pepper bacterial spot": "Pepper,_bell___Bacterial_spot",
    "cabbage alternaria leaf spot": "Cabbage___Black_rot",
    "cabbage black rot": "Cabbage___Black_rot",
    "carrot alternaria leaf blight": "Carrot___Alternaria_leaf_blight",
    "cherry powdery mildew": "Cherry_(including_sour)___Powdery_mildew",
    "citrus canker": "Citrus___Canker",
    "citrus greening disease": "Orange___Haunglongbing_(Citrus_greening)",
    "coffee leaf rust": "Coffee___Leaf_rust",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn northern leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust": "Corn_(maize)___Common_rust_",
    "cucumber downy mildew": "Cucumber___Downy_mildew",
    "cucumber powdery mildew": "Cucumber___Powdery_mildew",
    "eggplant cercospora leaf spot": "Eggplant___Leaf_spot",
    "garlic rust": "Garlic___Rust",
    "ginger leaf spot": "Ginger___Leaf_spot",
    "grape black rot": "Grape___Black_rot",
    "grape leaf spot": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "maple tar spot": "Maple___Tar_spot",
    "plum bacterial spot": "Plum___Bacterial_spot",
    "potato early blight": "Potato___Early_blight",
    "potato late blight": "Potato___Late_blight",
    "rice blast": "Rice___Leaf_blast",
    "soybean bacterial blight": "Soybean___Bacterial_blight",
    "soybean frog eye leaf spot": "Soybean___Frogeye_leaf_spot",
    "squash powdery mildew": "Squash___Powdery_mildew",
    "strawberry leaf scorch": "Strawberry___Leaf_scorch",
    "tomato bacterial leaf spot": "Tomato___Bacterial_spot",
    "tomato early blight": "Tomato___Early_blight",
    "tomato late blight": "Tomato___Late_blight",
    "tomato leaf mold": "Tomato___Leaf_Mold",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato yellow leaf curl virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato mosaic virus": "Tomato___Tomato_mosaic_virus",
    "wheat leaf rust": "Wheat___Leaf_rust",
    "wheat stripe rust": "Wheat___Yellow_Stripe_rust",
}


ONNX_IDX_TO_CLASS_LABEL = {
    0: "Apple___Apple_scab",
    1: "Apple___Black_rot",
    2: "Apple___Cedar_apple_rust",
    3: "Apple___healthy",
    4: "Blueberry___healthy",
    5: "Cherry_(including_sour)___Powdery_mildew",
    6: "Cherry_(including_sour)___healthy",
    7: "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    8: "Corn_(maize)___Common_rust_",
    9: "Corn_(maize)___Northern_Leaf_Blight",
    10: "Corn_(maize)___healthy",
    11: "Grape___Black_rot",
    12: "Grape___Esca_(Black_Measles)",
    13: "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    14: "Grape___healthy",
    15: "Orange___Haunglongbing_(Citrus_greening)",
    16: "Peach___Bacterial_spot",
    17: "Peach___healthy",
    18: "Pepper,_bell___Bacterial_spot",
    19: "Pepper,_bell___healthy",
    20: "Potato___Early_blight",
    21: "Potato___Late_blight",
    22: "Potato___healthy",
    23: "Raspberry___healthy",
    24: "Soybean___healthy",
    25: "Squash___Powdery_mildew",
    26: "Strawberry___Leaf_scorch",
    27: "Strawberry___healthy",
    28: "Tomato___Bacterial_spot",
    29: "Tomato___Early_blight",
    30: "Tomato___Late_blight",
    31: "Tomato___Leaf_Mold",
    32: "Tomato___Septoria_leaf_spot",
    33: "Tomato___Spider_mites Two-spotted_spider_mite",
    34: "Tomato___Target_Spot",
    35: "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    36: "Tomato___Tomato_mosaic_virus",
    37: "Tomato___healthy",
}

PLANTVILLAGE_SUPPORTED_CROPS = sorted(
    {parse_class_label(lbl)[0] for lbl in ONNX_IDX_TO_CLASS_LABEL.values()}
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over 1D logits vector."""
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _map_banana_label_to_db(raw_label: str) -> str:
    """Map fine-grained Banana ONNX label to our MySQL Banana disease knowledge class_label."""
    low = raw_label.lower()
    if "healthy" in low:
        return "Banana___healthy"
    if "panama" in low:
        return "Banana___Panama_wilt"
    if "sigatoka" in low or "black_leaf_streak" in low or "cordana" in low:
        return "Banana___Sigatoka_leaf_spot"
    return "Banana___Sigatoka_leaf_spot"


@dataclass
class PredictionResult:
    """Structured inference response consumed by Flask routes and templates."""

    model_ready: bool
    predicted_class_label: str = ""
    predicted_plant_name: str = ""
    predicted_disease_name: str = ""
    confidence_score: float = 0.0
    health_status: str = "Unknown"
    is_low_confidence: bool = False
    is_unsupported: bool = False
    is_demo_prediction: bool = False
    top_predictions: List[dict] = field(default_factory=list)
    inference_time_ms: int = 0
    heuristics: dict = field(default_factory=dict)
    message: str = ""


class PlantDiseasePredictor:
    """Thread-safe lazy loader and predictor supporting Keras and Multi-ONNX models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._class_indices: dict[int, str] = {}
        self._loaded_model_path: Optional[str] = None
        self._onnx_session = None
        self._loaded_onnx_path: Optional[str] = None
        self._cg_session = None
        self._loaded_cg_path: Optional[str] = None
        self._banana_session = None
        self._loaded_banana_path: Optional[str] = None
        self._banana_labels: List[str] = []
        self._dino_session = None
        self._loaded_dino_path: Optional[str] = None
        self._plantnet_session = None
        self._loaded_plantnet_path: Optional[str] = None
        self._plantnet_labels: List[dict] = []
        self._segformer_session = None
        self._loaded_segformer_path: Optional[str] = None
        self._segformer_labels: dict[int, str] = {}
        self._siglip_session = None
        self._loaded_siglip_path: Optional[str] = None
        self._siglip_names: List[str] = []
        self._siglip_embeds: Optional[np.ndarray] = None

    def is_keras_available(self, model_path: str, class_index_path: str) -> bool:
        """Check whether custom-trained Keras weights and class map exist on disk."""
        return os.path.isfile(model_path) and os.path.isfile(class_index_path)

    def is_onnx_available(self, onnx_model_path: Optional[str]) -> bool:
        """Check whether MobileNetV2 PlantVillage ONNX weights exist on disk."""
        return bool(onnx_model_path and os.path.isfile(onnx_model_path))

    def is_model_available(
        self,
        model_path: str,
        class_index_path: str,
        onnx_model_path: Optional[str] = None,
    ) -> bool:
        """Return True if either custom Keras or ONNX MobileNetV2 weights are available."""
        return self.is_keras_available(model_path, class_index_path) or self.is_onnx_available(
            onnx_model_path
        )

    def _ensure_keras_loaded(self, model_path: str, class_index_path: str) -> None:
        if self._model is not None and self._loaded_model_path == model_path:
            return
        with self._lock:
            if self._model is not None and self._loaded_model_path == model_path:
                return
            import tensorflow as tf

            self._model = tf.keras.models.load_model(model_path)
            with open(class_index_path, "r", encoding="utf-8") as f:
                raw_map = json.load(f)
            self._class_indices = {int(k): v for k, v in raw_map.items()}
            self._loaded_model_path = model_path

    def _ensure_onnx_loaded(self, onnx_model_path: str, cropguard_path: Optional[str] = None) -> None:
        import onnxruntime as ort

        with self._lock:
            if self._onnx_session is None or self._loaded_onnx_path != onnx_model_path:
                self._onnx_session = ort.InferenceSession(
                    onnx_model_path, providers=["CPUExecutionProvider"]
                )
                self._loaded_onnx_path = onnx_model_path

            if cropguard_path and os.path.isfile(cropguard_path):
                if self._cg_session is None or self._loaded_cg_path != cropguard_path:
                    self._cg_session = ort.InferenceSession(
                        cropguard_path, providers=["CPUExecutionProvider"]
                    )
                    self._loaded_cg_path = cropguard_path

    def _ensure_banana_loaded(self, banana_onnx_path: str, banana_classes_path: str) -> None:
        import onnxruntime as ort

        with self._lock:
            if self._banana_session is None or self._loaded_banana_path != banana_onnx_path:
                self._banana_session = ort.InferenceSession(
                    banana_onnx_path, providers=["CPUExecutionProvider"]
                )
                with open(banana_classes_path, "r", encoding="utf-8") as f:
                    self._banana_labels = json.load(f)
                self._loaded_banana_path = banana_onnx_path

    def _ensure_aux_models_loaded(
        self,
        dinov2_onnx_path: Optional[str] = None,
        plantnet_onnx_path: Optional[str] = None,
        plantnet_labels_path: Optional[str] = None,
        segformer_onnx_path: Optional[str] = None,
        segformer_labels_path: Optional[str] = None,
        siglip_vision_path: Optional[str] = None,
        siglip_embeds_path: Optional[str] = None,
    ) -> None:
        import onnxruntime as ort

        with self._lock:
            if dinov2_onnx_path and os.path.isfile(dinov2_onnx_path):
                if self._dino_session is None or self._loaded_dino_path != dinov2_onnx_path:
                    self._dino_session = ort.InferenceSession(
                        dinov2_onnx_path, providers=["CPUExecutionProvider"]
                    )
                    self._loaded_dino_path = dinov2_onnx_path

            if (
                plantnet_onnx_path
                and plantnet_labels_path
                and os.path.isfile(plantnet_onnx_path)
                and os.path.isfile(plantnet_labels_path)
            ):
                if self._plantnet_session is None or self._loaded_plantnet_path != plantnet_onnx_path:
                    self._plantnet_session = ort.InferenceSession(
                        plantnet_onnx_path, providers=["CPUExecutionProvider"]
                    )
                    with open(plantnet_labels_path, "r", encoding="utf-8") as f:
                        self._plantnet_labels = json.load(f)
                    self._loaded_plantnet_path = plantnet_onnx_path

            if (
                segformer_onnx_path
                and segformer_labels_path
                and os.path.isfile(segformer_onnx_path)
                and os.path.isfile(segformer_labels_path)
            ):
                if self._segformer_session is None or self._loaded_segformer_path != segformer_onnx_path:
                    self._segformer_session = ort.InferenceSession(
                        segformer_onnx_path, providers=["CPUExecutionProvider"]
                    )
                    with open(segformer_labels_path, "r", encoding="utf-8") as f:
                        raw_sf = json.load(f)
                    self._segformer_labels = {int(k): v for k, v in raw_sf.items()}
                    self._loaded_segformer_path = segformer_onnx_path

            if (
                siglip_vision_path
                and siglip_embeds_path
                and os.path.isfile(siglip_vision_path)
                and os.path.isfile(siglip_embeds_path)
            ):
                if self._siglip_session is None or self._loaded_siglip_path != siglip_vision_path:
                    self._siglip_session = ort.InferenceSession(
                        siglip_vision_path, providers=["CPUExecutionProvider"]
                    )
                    npz = np.load(siglip_embeds_path, allow_pickle=False)
                    self._siglip_names = [str(n) for n in npz["names"]]
                    self._siglip_embeds = npz["embeds"].astype(np.float32)
                    self._loaded_siglip_path = siglip_vision_path

    def _run_plantnet(self, image_path: str) -> Optional[dict]:
        """Run 7,806-species PlantNet MobileNetV4 ONNX to identify real plant species & genus."""
        if self._plantnet_session is None or not self._plantnet_labels:
            return None

        tensor = preprocess_image_for_imagenet_onnx(image_path, size=512, use_bicubic=True)
        in_name = self._plantnet_session.get_inputs()[0].name
        logits = self._plantnet_session.run(["logits"], {in_name: tensor})[0][0]
        probs = _softmax(logits)

        top_indices = np.argsort(probs)[::-1][:25]
        top_idx = int(top_indices[0])
        second_prob = float(probs[int(top_indices[1])])
        top_entry = self._plantnet_labels[top_idx]
        top_species = top_entry.get("species", "")
        top_genus = top_entry.get("genus", "")
        top_prob = float(probs[top_idx])

        # Aggregate probabilities per botanical genus across top-25 predictions
        genus_scores: dict[str, float] = {}
        for idx in top_indices:
            entry = self._plantnet_labels[int(idx)]
            g = entry.get("genus", "")
            if g:
                genus_scores[g] = genus_scores.get(g, 0.0) + float(probs[int(idx)])

        ranked_genera = sorted(genus_scores.items(), key=lambda x: -x[1])
        best_genus, best_genus_prob = ranked_genera[0] if ranked_genera else (top_genus, top_prob)
        second_genus_prob = ranked_genera[1][1] if len(ranked_genera) > 1 else 0.0

        sp_low = top_species.lower()
        detected_crop = ""
        is_strong_species = top_prob >= 0.08 and top_prob >= 2.2 * second_prob
        for sp_prefix, crop_name in PLANTNET_SPECIES_TO_CROP.items():
            if sp_low.startswith(sp_prefix):
                detected_crop = crop_name
                break

        if not detected_crop:
            detected_crop = PLANTNET_GENUS_TO_CROP.get(best_genus.lower(), "")

        # Prefer the highest-scoring species within the winning genus for cleaner labeling
        genus_species = top_species
        for idx in top_indices:
            e = self._plantnet_labels[int(idx)]
            if e.get("genus", "").lower() == best_genus.lower():
                genus_species = e.get("species", top_species)
                break

        # Clean binomial string without taxonomy author abbreviations
        clean_binomial = " ".join(genus_species.split()[:2]) if genus_species else best_genus
        return {
            "top_species": clean_binomial,
            "top_species_raw": top_species,
            "top_species_prob": round(top_prob, 4),
            "second_species_prob": round(second_prob, 4),
            "is_strong_species": is_strong_species,
            "top_genus": best_genus,
            "top_genus_prob": round(best_genus_prob, 4),
            "second_genus_prob": round(second_genus_prob, 4),
            "detected_crop": detected_crop or clean_binomial,
            "mapped_crop": detected_crop,
        }

    def _run_segformer(self, image_path: str) -> Optional[dict]:
        """Run 117-class PlantDoctor SegFormer-B4 INT8 ONNX for leaf lesion segmentation."""
        if self._segformer_session is None or not self._segformer_labels:
            return None

        tensor = preprocess_image_for_imagenet_onnx(image_path, size=512, use_bicubic=False)
        in_name = self._segformer_session.get_inputs()[0].name
        logits_map = self._segformer_session.run(None, {in_name: tensor})[0][0]  # [C, H, W]
        pred_map = np.argmax(logits_map, axis=0)
        vals, cnts = np.unique(pred_map, return_counts=True)
        fg_total = sum(int(c) for v, c in zip(vals, cnts) if int(v) != 0)
        if fg_total <= 0:
            return None

        ranked = [
            (self._segformer_labels.get(int(v), ""), float(c) / fg_total)
            for v, c in sorted(zip(vals, cnts), key=lambda x: -x[1])
            if int(v) != 0 and self._segformer_labels.get(int(v), "")
        ]
        if not ranked:
            return None

        top_label, top_share = ranked[0]
        top_crop = top_label.split(" ", 1)[0].strip().capitalize()
        if top_label.lower().startswith("bell pepper"):
            top_crop = "Pepper Bell"
        return {
            "top_label": top_label,
            "top_share": round(top_share, 4),
            "top_crop": top_crop,
            "top_classes": [(lbl, round(sh, 4)) for lbl, sh in ranked[:4]],
            "db_class_label": SEGFORMER_TO_DB_LABEL.get(top_label.lower(), ""),
        }

    def _run_siglip(self, image_path: str) -> Optional[dict]:
        """Run Google SigLIP Vision ONNX against precomputed 54 plant/tree text embeddings."""
        if self._siglip_session is None or self._siglip_embeds is None or not self._siglip_names:
            return None

        with Image.open(image_path) as im:
            resized = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
            arr = (np.asarray(resized, dtype=np.float32) / 255.0 - 0.5) / 0.5
        tensor = np.expand_dims(arr.transpose(2, 0, 1), 0).astype(np.float32)

        in_name = self._siglip_session.get_inputs()[0].name
        v_emb = self._siglip_session.run(["pooler_output"], {in_name: tensor})[0]
        norm = np.linalg.norm(v_emb, axis=-1, keepdims=True)
        v_emb = v_emb / np.where(norm > 0, norm, 1.0)
        sims = (v_emb @ self._siglip_embeds.T)[0]
        top_idx = np.argsort(sims)[::-1][:5]
        top1_score = float(sims[int(top_idx[0])])
        top2_score = float(sims[int(top_idx[1])]) if len(top_idx) > 1 else 0.0
        return {
            "top_crop": self._siglip_names[int(top_idx[0])],
            "top_score": round(top1_score, 4),
            "second_score": round(top2_score, 4),
            "margin": round(top1_score - top2_score, 4),
            "top5": [(self._siglip_names[int(i)], round(float(sims[int(i)]), 4)) for i in top_idx],
        }

    def _resolve_db_disease_for_host(
        self,
        image_path: str,
        host_crop: str,
        botanical_species: str,
        available_labels: List[str],
        heuristics: dict,
        sf_info: Optional[dict],
        confidence_score: float,
        confidence_threshold: float,
        backend_note: str,
        extra_meta: dict,
        elapsed_ms: int,
    ) -> Optional[PredictionResult]:
        """Match a recognized plant or tree host cleanly to its curated DB pathology profile."""
        crop_db_labels = [
            lbl for lbl in (available_labels or [])
            if parse_class_label(lbl)[0].lower() == host_crop.lower()
        ]
        if not crop_db_labels:
            return None

        visual_meta = analyze_leaf_visual_pathology(
            image_path,
            botanical_context={
                "detected_plant": host_crop,
                "detected_species": botanical_species,
                "segformer_label": sf_info["top_label"] if sf_info else "",
            },
        )
        m = visual_meta.get("metrics", {})
        syndrome = visual_meta.get("syndrome", "")
        healthy_lbl = next((l for l in crop_db_labels if "healthy" in l.lower()), None)
        disease_lbls = [l for l in crop_db_labels if "healthy" not in l.lower()]

        chosen_lbl = crop_db_labels[0]
        if healthy_lbl and m.get("brown_pct", 0) < 4.5 and m.get("yellow_pct", 0) < 8.0 and m.get("white_pct", 0) < 9.0:
            chosen_lbl = healthy_lbl
        elif disease_lbls:
            if "mildew" in syndrome or m.get("white_pct", 0) >= 10.0:
                chosen_lbl = next((l for l in disease_lbls if "mildew" in l.lower()), disease_lbls[0])
            elif m.get("yellow_pct", 0) >= 12.0 and m.get("brown_pct", 0) < 6.0:
                chosen_lbl = next(
                    (l for l in disease_lbls if any(k in l.lower() for k in ("mosaic", "curl", "yellow", "rust"))),
                    disease_lbls[0],
                )
            else:
                chosen_lbl = next(
                    (l for l in disease_lbls if any(k in l.lower() for k in ("spot", "blight", "rust", "anthracnose", "canker", "tar"))),
                    disease_lbls[0],
                )

        p_name, d_name = parse_class_label(chosen_lbl)
        meta = dict(extra_meta)
        meta["detected_crop"] = host_crop
        return PredictionResult(
            model_ready=True,
            predicted_class_label=chosen_lbl,
            predicted_plant_name=p_name,
            predicted_disease_name=d_name,
            confidence_score=confidence_score,
            health_status="Healthy" if "healthy" in chosen_lbl.lower() else "Diseased",
            is_low_confidence=confidence_score < confidence_threshold,
            is_unsupported=False,
            top_predictions=[{"class_label": chosen_lbl, "plant_name": p_name, "disease_name": d_name, "confidence": confidence_score, **meta}],
            inference_time_ms=elapsed_ms,
            heuristics=heuristics,
            message=backend_note,
        )

    def _run_banana_onnx(
        self,
        image_path: str,
        banana_onnx_path: str,
        banana_classes_path: str,
        heuristics: dict,
        confidence_threshold: float,
    ) -> PredictionResult:
        """Run dedicated 384x384 Banana leaf disease ONNX classifier."""
        start_t = time.perf_counter()
        self._ensure_banana_loaded(banana_onnx_path, banana_classes_path)

        with Image.open(image_path) as im:
            resized = im.convert("RGB").resize((384, 384), Image.Resampling.BILINEAR)
            arr = (np.asarray(resized, dtype=np.float32) / 255.0 - 0.5) / 0.5
        tensor = np.expand_dims(arr.transpose(2, 0, 1), 0).astype(np.float32)

        in_name = self._banana_session.get_inputs()[0].name
        logits = self._banana_session.run(None, {in_name: tensor})[0][0]
        probs = _softmax(logits)
        elapsed_ms = int((time.perf_counter() - start_t) * 1000)

        top_indices = np.argsort(probs)[::-1][:3]
        top_predictions = []
        for idx in top_indices:
            raw_lbl = self._banana_labels[int(idx)]
            db_lbl = _map_banana_label_to_db(raw_lbl)
            top_predictions.append(
                {
                    "class_label": db_lbl,
                    "plant_name": "Banana",
                    "disease_name": raw_lbl,
                    "confidence": round(float(probs[idx]), 4),
                }
            )

        best = top_predictions[0]
        conf = best["confidence"]
        is_healthy = "healthy" in best["disease_name"].lower()
        return PredictionResult(
            model_ready=True,
            predicted_class_label=best["class_label"],
            predicted_plant_name="Banana",
            predicted_disease_name=best["disease_name"],
            confidence_score=conf,
            health_status="Healthy" if is_healthy else "Diseased",
            is_low_confidence=conf < confidence_threshold,
            is_unsupported=False,
            is_demo_prediction=False,
            top_predictions=top_predictions,
            inference_time_ms=elapsed_ms,
            heuristics=heuristics,
            message="Inference powered by specialized Banana Leaf Disease ONNX classifier.",
        )

    def _format_probability_result(
        self,
        probs: np.ndarray,
        idx_map: dict[int, str],
        elapsed_ms: int,
        heuristics: dict,
        confidence_threshold: float,
        unsupported_threshold: float,
        backend_note: str = "",
        force_unsupported: bool = False,
        allowed_indices: Optional[List[int]] = None,
        custom_plant_name: str = "",
        custom_disease_name: str = "",
        extra_meta: Optional[dict] = None,
    ) -> PredictionResult:
        """Convert probability vector and visual heuristics into structured PredictionResult."""
        working_probs = probs.copy()
        if allowed_indices:
            mask = np.zeros_like(working_probs)
            mask[allowed_indices] = working_probs[allowed_indices]
            total = float(np.sum(mask))
            working_probs = (mask / total) if total > 0 else mask

        top_indices = np.argsort(working_probs)[::-1][:3]
        top_predictions = []
        for idx in top_indices:
            if float(working_probs[idx]) <= 0.0 and allowed_indices and int(idx) not in allowed_indices:
                continue
            lbl = idx_map.get(int(idx), f"Class_{idx}")
            p_name, d_name = parse_class_label(lbl)
            top_predictions.append(
                {
                    "class_label": lbl,
                    "plant_name": p_name,
                    "disease_name": d_name,
                    "confidence": round(float(working_probs[idx]), 4),
                }
            )

        if extra_meta and top_predictions:
            top_predictions[0].update({k: v for k, v in extra_meta.items() if v})

        best = top_predictions[0]
        conf = best["confidence"]
        is_unsupported = (
            force_unsupported
            or conf < unsupported_threshold
            or bool(heuristics.get("low_foliage_signal") and conf < 0.70)
        )
        is_low_conf = conf < confidence_threshold or is_unsupported

        if is_unsupported:
            plant_disp = custom_plant_name or "Unsupported / Outside CNN Crops"
            disease_disp = (
                custom_disease_name
                or f"Uncertain Match (Closest: {best['plant_name']} — {best['disease_name']})"
            )
            return PredictionResult(
                model_ready=True,
                predicted_class_label="Unsupported___Out_Of_Scope_Or_Uncertain",
                predicted_plant_name=plant_disp,
                predicted_disease_name=disease_disp,
                confidence_score=conf,
                health_status="Unsupported",
                is_low_confidence=True,
                is_unsupported=True,
                is_demo_prediction=False,
                top_predictions=top_predictions,
                inference_time_ms=elapsed_ms,
                heuristics=heuristics,
                message=backend_note,
            )

        health_status = "Healthy" if "healthy" in best["class_label"].lower() else "Diseased"
        return PredictionResult(
            model_ready=True,
            predicted_class_label=best["class_label"],
            predicted_plant_name=best["plant_name"],
            predicted_disease_name=best["disease_name"],
            confidence_score=conf,
            health_status=health_status,
            is_low_confidence=is_low_conf,
            is_unsupported=False,
            is_demo_prediction=False,
            top_predictions=top_predictions,
            inference_time_ms=elapsed_ms,
            heuristics=heuristics,
            message=backend_note,
        )

    def _combine_plantvillage_probs(
        self,
        probs_mv2: np.ndarray,
        probs_cg: Optional[np.ndarray],
        probs_dino: Optional[np.ndarray],
    ) -> np.ndarray:
        """Blend available PlantVillage ONNX probabilities with DINOv2-weighted robustness."""
        weighted = np.zeros_like(probs_mv2, dtype=np.float32)
        total_w = 0.0
        if probs_dino is not None:
            weighted += 0.50 * probs_dino
            total_w += 0.50
        if probs_cg is not None:
            cg_w = 0.22 if probs_dino is not None else 0.45
            weighted += cg_w * probs_cg
            total_w += cg_w
        mv2_w = 0.28 if probs_dino is not None else (0.55 if probs_cg is not None else 1.0)
        weighted += mv2_w * probs_mv2
        total_w += mv2_w
        return weighted / (total_w or 1.0)

    def predict(
        self,
        image_path: str,
        model_path: str,
        class_index_path: str,
        confidence_threshold: float = 0.60,
        unsupported_threshold: float = 0.35,
        demo_mode: bool = False,
        available_labels: Optional[List[str]] = None,
        onnx_model_path: Optional[str] = None,
        cropguard_onnx_path: Optional[str] = None,
        banana_onnx_path: Optional[str] = None,
        banana_classes_path: Optional[str] = None,
        selected_crop: Optional[str] = None,
        dinov2_onnx_path: Optional[str] = None,
        plantnet_onnx_path: Optional[str] = None,
        plantnet_labels_path: Optional[str] = None,
        segformer_onnx_path: Optional[str] = None,
        segformer_labels_path: Optional[str] = None,
        siglip_vision_path: Optional[str] = None,
        siglip_embeds_path: Optional[str] = None,
        vision_api_key: Optional[str] = None,
        vision_api_base_url: Optional[str] = None,
        vision_api_model: Optional[str] = None,
    ) -> PredictionResult:
        """Run preprocessing, visual leaf checks, and Vision API / Multi-ONNX inference."""
        heuristics = check_leaf_visual_heuristics(image_path)
        if not heuristics.get("valid", True):
            return PredictionResult(
                model_ready=True,
                predicted_class_label="Unsupported___Blank_or_Unreadable",
                predicted_plant_name="Unsupported",
                predicted_disease_name="Unreadable or Blank Image",
                confidence_score=0.0,
                health_status="Unsupported",
                is_low_confidence=True,
                is_unsupported=True,
                heuristics=heuristics,
                message="Uploaded image appears blank or unreadable. Please upload a clear leaf photo.",
            )

        crop_clean = (selected_crop or "").strip()

        clean_api_key = (vision_api_key or "").strip()
        vision_fallback_prefix = ""
        if clean_api_key:
            from utils.vision_api import analyze_leaf_with_vision_api_detailed

            start_t = time.perf_counter()
            vis, vis_err = analyze_leaf_with_vision_api_detailed(
                image_path=image_path,
                api_key=clean_api_key,
                base_url=vision_api_base_url or "",
                model=vision_api_model or "",
                selected_crop=crop_clean,
                available_labels=available_labels,
            )
            if vis_err:
                vision_fallback_prefix = f"Vision API fallback ({vis_err}): "
            if vis:
                elapsed_ms = int((time.perf_counter() - start_t) * 1000)
                if not vis.get("is_plant_leaf", True):
                    return PredictionResult(
                        model_ready=True,
                        predicted_class_label="Unsupported___Non_Leaf_Image",
                        predicted_plant_name="Unsupported",
                        predicted_disease_name="Not a Plant or Leaf Photo",
                        confidence_score=float(vis.get("confidence", 0.90)),
                        health_status="Unsupported",
                        is_low_confidence=False,
                        is_unsupported=True,
                        inference_time_ms=elapsed_ms,
                        heuristics=heuristics,
                        message=(
                            f"Vision AI ({vis.get('provider')}) did not detect a plant or leaf in this photo. "
                            "Please upload a clear plant leaf or foliage image."
                        ),
                    )

                conf = float(vis.get("confidence", 0.85))
                is_healthy = bool(vis.get("is_healthy", False))
                health_status = "Healthy" if is_healthy else "Diseased"
                top_item = {
                    "class_label": vis["class_label"],
                    "plant_name": vis["plant_name"],
                    "disease_name": vis["disease_name"],
                    "confidence": round(conf, 4),
                    "confidence_percent": round(conf * 100.0, 2),
                    "detected_crop": vis["plant_name"],
                    "botanical_species": vis.get("scientific_name", ""),
                    "vision_analysis": vis,
                }
                provider_lbl = f"{vis.get('provider', 'Vision AI')} ({vis.get('model', 'vision')})"
                return PredictionResult(
                    model_ready=True,
                    predicted_class_label=vis["class_label"],
                    predicted_plant_name=vis["plant_name"],
                    predicted_disease_name=vis["disease_name"],
                    confidence_score=round(conf, 4),
                    health_status=health_status,
                    is_low_confidence=conf < confidence_threshold,
                    is_unsupported=conf < unsupported_threshold,
                    is_demo_prediction=False,
                    top_predictions=[top_item],
                    inference_time_ms=elapsed_ms,
                    heuristics=heuristics,
                    message=(
                        f"Real-time {provider_lbl} leaf pathology diagnosis"
                        + (" (matched local knowledge profile)" if vis.get("matched_db") else " (live AI profile)")
                        + "."
                    ),
                )

        # Specialized Banana ONNX classifier when user picks Banana
        if (
            crop_clean.lower() == "banana"
            and banana_onnx_path
            and banana_classes_path
            and os.path.isfile(banana_onnx_path)
            and os.path.isfile(banana_classes_path)
        ):
            return self._run_banana_onnx(
                image_path=image_path,
                banana_onnx_path=banana_onnx_path,
                banana_classes_path=banana_classes_path,
                heuristics=heuristics,
                confidence_threshold=confidence_threshold,
            )

        # 1. Try custom Keras model if present
        if self.is_keras_available(model_path, class_index_path):
            try:
                start_t = time.perf_counter()
                self._ensure_keras_loaded(model_path, class_index_path)
                batch_tensor = preprocess_image_for_mobilenet(image_path)
                probs = self._model.predict(batch_tensor, verbose=0)[0]
                elapsed_ms = int((time.perf_counter() - start_t) * 1000)
                return self._format_probability_result(
                    probs=probs,
                    idx_map=self._class_indices,
                    elapsed_ms=elapsed_ms,
                    heuristics=heuristics,
                    confidence_threshold=confidence_threshold,
                    unsupported_threshold=unsupported_threshold,
                )
            except Exception:
                if not self.is_onnx_available(onnx_model_path):
                    raise

        # 2. Multi-ONNX Engine (MobileNetV2 + CropGuard ResNet50 + DINOv2 + PlantNet + SegFormer)
        if self.is_onnx_available(onnx_model_path):
            start_t = time.perf_counter()
            model_dir = os.path.dirname(onnx_model_path)
            dino_p = dinov2_onnx_path or os.path.join(model_dir, "dinov2_plant_disease.onnx")
            pn_p = plantnet_onnx_path or os.path.join(model_dir, "plantnet_species.onnx")
            pn_lbl_p = plantnet_labels_path or os.path.join(model_dir, "plantnet_labels.json")
            sf_p = segformer_onnx_path or os.path.join(model_dir, "segformer_plantdoctor.onnx")
            sf_lbl_p = segformer_labels_path or os.path.join(model_dir, "segformer_labels.json")
            sig_v_p = siglip_vision_path or os.path.join(model_dir, "siglip_vision.onnx")
            sig_e_p = siglip_embeds_path or os.path.join(model_dir, "siglip_plant_embeds.npz")

            self._ensure_onnx_loaded(onnx_model_path, cropguard_onnx_path)
            self._ensure_aux_models_loaded(
                dinov2_onnx_path=dino_p,
                plantnet_onnx_path=pn_p,
                plantnet_labels_path=pn_lbl_p,
                segformer_onnx_path=sf_p,
                segformer_labels_path=sf_lbl_p,
                siglip_vision_path=sig_v_p,
                siglip_embeds_path=sig_e_p,
            )

            mv2_in = self._onnx_session.get_inputs()[0].name
            probs_mv2 = _softmax(
                self._onnx_session.run(None, {mv2_in: preprocess_image_for_onnx(image_path)})[0][0]
            )

            probs_cg = None
            if self._cg_session is not None:
                cg_in = self._cg_session.get_inputs()[0].name
                probs_cg = _softmax(
                    self._cg_session.run(None, {cg_in: preprocess_image_for_imagenet_onnx(image_path)})[0][0]
                )

            probs_dino = None
            if self._dino_session is not None:
                dn_in = self._dino_session.get_inputs()[0].name
                probs_dino = _softmax(
                    self._dino_session.run(None, {dn_in: preprocess_image_for_imagenet_onnx(image_path)})[0][0]
                )

            pn_info = self._run_plantnet(image_path) if not crop_clean else None
            sf_info = self._run_segformer(image_path)
            extra_meta = {
                "botanical_species": pn_info["top_species"] if pn_info else "",
                "detected_crop": (pn_info.get("mapped_crop") or pn_info.get("detected_crop", "")) if pn_info else crop_clean,
                "segformer_label": sf_info["top_label"] if sf_info else "",
            }
            ens_pv = self._combine_plantvillage_probs(probs_mv2, probs_cg, probs_dino)

            # Case A: User selected a PlantVillage crop explicitly -> constrain to that crop
            if crop_clean and crop_clean in PLANTVILLAGE_SUPPORTED_CROPS:
                allowed = [
                    idx
                    for idx, lbl in ONNX_IDX_TO_CLASS_LABEL.items()
                    if parse_class_label(lbl)[0].lower() == crop_clean.lower()
                ]
                elapsed_ms = int((time.perf_counter() - start_t) * 1000)
                return self._format_probability_result(
                    probs=ens_pv,
                    idx_map=ONNX_IDX_TO_CLASS_LABEL,
                    elapsed_ms=elapsed_ms,
                    heuristics=heuristics,
                    confidence_threshold=confidence_threshold,
                    unsupported_threshold=0.15,
                    backend_note=f"Crop-guided Multi-ONNX classification for {crop_clean}.",
                    allowed_indices=allowed,
                    extra_meta=extra_meta,
                )

            # Case B: User selected another DB crop (e.g. Rice/Wheat/Coffee/Soybean) -> try SegFormer crop classes first
            if crop_clean and sf_info:
                matching_sf = [
                    (lbl, share)
                    for lbl, share in sf_info["top_classes"]
                    if crop_clean.lower() in lbl.lower() and lbl.lower() in SEGFORMER_TO_DB_LABEL
                ]
                if matching_sf:
                    db_lbl = SEGFORMER_TO_DB_LABEL[matching_sf[0][0].lower()]
                    p_name, d_name = parse_class_label(db_lbl)
                    conf = round(min(0.90, 0.55 + 0.35 * matching_sf[0][1]), 4)
                    elapsed_ms = int((time.perf_counter() - start_t) * 1000)
                    return PredictionResult(
                        model_ready=True,
                        predicted_class_label=db_lbl,
                        predicted_plant_name=p_name,
                        predicted_disease_name=d_name,
                        confidence_score=conf,
                        health_status="Diseased",
                        is_low_confidence=conf < confidence_threshold,
                        is_unsupported=False,
                        top_predictions=[{"class_label": db_lbl, "plant_name": p_name, "disease_name": d_name, "confidence": conf, **extra_meta}],
                        inference_time_ms=elapsed_ms,
                        heuristics=heuristics,
                        message=f"Crop-guided PlantDoctor SegFormer-B4 lesion match ({matching_sf[0][0]}).",
                    )

            if crop_clean and available_labels:
                crop_labels = [
                    lbl for lbl in available_labels
                    if parse_class_label(lbl)[0].lower() == crop_clean.lower()
                ]
                if crop_labels:
                    return self._demo_preview_prediction(
                        image_path=image_path,
                        heuristics=heuristics,
                        available_labels=crop_labels,
                        confidence_threshold=confidence_threshold,
                        unsupported_threshold=unsupported_threshold,
                        forced_crop=crop_clean,
                    )

            # Case C: Auto-Detect with SigLIP + PlantNet + SegFormer + PlantVillage Fusion
            pn_crop = (pn_info.get("mapped_crop") or "") if pn_info else ""
            sf_crop = sf_info.get("top_crop", "") if sf_info else ""
            sig_info = self._run_siglip(image_path)
            sig_crop = sig_info["top_crop"] if sig_info else ""
            sig_confident = bool(
                sig_info and sig_info["top_score"] >= 0.075 and sig_info["margin"] >= 0.005
            )
            if sig_confident and not extra_meta.get("detected_crop"):
                extra_meta["detected_crop"] = sig_crop

            # C1. Auto-route Banana to specialized 17-class Banana ONNX (guard against SegFormer mistaking Palm/Coconut/Bamboo for Banana)
            banana_confirmed = (
                (pn_crop == "Banana" and pn_info["top_genus_prob"] >= 0.08)
                or (sf_crop == "Banana" and sf_info["top_share"] >= 0.50 and (not sig_confident or sig_crop == "Banana"))
                or (sig_confident and sig_crop == "Banana" and sig_info["margin"] >= 0.007)
            )
            if (
                banana_onnx_path
                and banana_classes_path
                and os.path.isfile(banana_onnx_path)
                and os.path.isfile(banana_classes_path)
                and banana_confirmed
            ):
                ban_res = self._run_banana_onnx(
                    image_path=image_path,
                    banana_onnx_path=banana_onnx_path,
                    banana_classes_path=banana_classes_path,
                    heuristics=heuristics,
                    confidence_threshold=confidence_threshold,
                )
                if ban_res.top_predictions:
                    ban_res.top_predictions[0].update({k: v for k, v in extra_meta.items() if v})
                ban_res.message = vision_fallback_prefix + (
                    f"Auto-routed via SigLIP ({sig_crop}) & SegFormer -> Specialized Banana ONNX classifier."
                    if sig_crop == "Banana"
                    else f"Auto-routed via PlantNet ({pn_info['top_species']}) & SegFormer -> Specialized Banana ONNX classifier."
                    if pn_info
                    else "Auto-routed via SegFormer -> Specialized Banana ONNX classifier."
                )
                return ban_res

            # C2. PlantNet strong botanical match inside 14 PlantVillage crops (e.g., Solanum tuberosum -> Potato)
            if pn_crop in PLANTVILLAGE_SUPPORTED_CROPS and (
                pn_info["is_strong_species"] or pn_crop.lower() == sf_crop.lower() or pn_crop.lower() == sig_crop.lower()
            ):
                allowed = [
                    idx
                    for idx, lbl in ONNX_IDX_TO_CLASS_LABEL.items()
                    if parse_class_label(lbl)[0].lower() == pn_crop.lower()
                ]
                blended = ens_pv.copy()
                if sf_info:
                    # Align disease syndrome suffix from SegFormer (e.g. 'late blight', 'early blight', 'scab')
                    sf_low = sf_info["top_label"].lower()
                    syndrome_terms = [w for w in ("late blight", "early blight", "septoria", "scab", "rust", "powdery mildew", "black rot", "bacterial", "leaf mold", "leaf scorch") if w in sf_low]
                    if syndrome_terms:
                        mask = np.zeros_like(blended)
                        mask[allowed] = blended[allowed]
                        sub_total = float(np.sum(mask))
                        if sub_total > 0:
                            mask /= sub_total
                        prior = np.zeros_like(blended)
                        matched_indices = [
                            idx for idx in allowed
                            if any(t in ONNX_IDX_TO_CLASS_LABEL[idx].lower().replace("_", " ") for t in syndrome_terms)
                        ]
                        if matched_indices:
                            for idx in matched_indices:
                                prior[idx] = 1.0 / len(matched_indices)
                            blended = 0.62 * mask + 0.38 * prior

                elapsed_ms = int((time.perf_counter() - start_t) * 1000)
                return self._format_probability_result(
                    probs=blended,
                    idx_map=ONNX_IDX_TO_CLASS_LABEL,
                    elapsed_ms=elapsed_ms,
                    heuristics=heuristics,
                    confidence_threshold=confidence_threshold,
                    unsupported_threshold=0.20,
                    backend_note=vision_fallback_prefix + f"Botanical species '{pn_info['top_species']}' ({pn_crop}) verified by PlantNet + Multi-ONNX pathology.",
                    allowed_indices=allowed,
                    extra_meta=extra_meta,
                )

            # C3. Non-PlantVillage Crops directly covered by SegFormer + MySQL DB (Rice, Wheat, Coffee, Citrus, Soybean)
            if sf_info and sf_info.get("db_class_label") and sf_info["top_share"] >= 0.45:
                db_lbl = sf_info["db_class_label"]
                db_crop = parse_class_label(db_lbl)[0]
                sig_agrees_or_uncertain = (not sig_confident) or (sig_crop.lower() == db_crop.lower())
                if db_crop not in PLANTVILLAGE_SUPPORTED_CROPS and sig_agrees_or_uncertain and (
                    not pn_crop or pn_crop.lower() == db_crop.lower() or not pn_info["is_strong_species"]
                ):
                    p_name, d_name = parse_class_label(db_lbl)
                    conf = round(min(0.89, 0.52 + 0.36 * sf_info["top_share"]), 4)
                    elapsed_ms = int((time.perf_counter() - start_t) * 1000)
                    return PredictionResult(
                        model_ready=True,
                        predicted_class_label=db_lbl,
                        predicted_plant_name=p_name,
                        predicted_disease_name=d_name,
                        confidence_score=conf,
                        health_status="Diseased",
                        is_low_confidence=conf < confidence_threshold,
                        is_unsupported=False,
                        top_predictions=[{"class_label": db_lbl, "plant_name": p_name, "disease_name": d_name, "confidence": conf, **extra_meta}],
                        inference_time_ms=elapsed_ms,
                        heuristics=heuristics,
                        message=vision_fallback_prefix + f"Real-world PlantDoctor SegFormer-B4 identification ({sf_info['top_label']}).",
                    )

            # C4. Recognized Plant or Tree outside PlantVillage (Rose, Neem, Oak, Pine, Hibiscus, Maple, etc.)
            pn_host_trusted = (
                pn_info
                and pn_crop
                and pn_crop not in PLANTVILLAGE_SUPPORTED_CROPS
                and pn_crop != "Solanum"
                and (pn_info["is_strong_species"] or pn_info["top_genus_prob"] >= 0.075)
                and (not sig_confident or sig_info["margin"] < 0.008 or pn_crop.lower() == sig_crop.lower() or pn_info["is_strong_species"])
            )
            if pn_host_trusted:
                plant_disp = f"{pn_crop} ({pn_info['top_species']})" if pn_info["top_species"] else pn_crop
                elapsed_ms = int((time.perf_counter() - start_t) * 1000)
                db_match = self._resolve_db_disease_for_host(
                    image_path=image_path,
                    host_crop=pn_crop,
                    botanical_species=pn_info["top_species"],
                    available_labels=available_labels or [],
                    heuristics=heuristics,
                    sf_info=sf_info,
                    confidence_score=round(min(0.84, 0.58 + pn_info["top_genus_prob"] * 1.4), 4),
                    confidence_threshold=confidence_threshold,
                    backend_note=vision_fallback_prefix + (
                        f"PlantNet identified botanical species '{pn_info['top_species']}' ({pn_crop}); "
                        "condition matched via OpenCV lesion morphology & SegFormer visual screening."
                    ),
                    extra_meta=extra_meta,
                    elapsed_ms=elapsed_ms,
                )
                if db_match is not None:
                    return db_match

                disease_disp = (
                    sf_info["top_label"].title()
                    if (sf_crop.lower() == pn_crop.lower() and sf_info)
                    else f"{pn_crop} Foliar Disorder (PlantNet Host + Visual Screening)"
                )
                return self._format_probability_result(
                    probs=ens_pv,
                    idx_map=ONNX_IDX_TO_CLASS_LABEL,
                    elapsed_ms=elapsed_ms,
                    heuristics=heuristics,
                    confidence_threshold=confidence_threshold,
                    unsupported_threshold=unsupported_threshold,
                    backend_note=vision_fallback_prefix + (
                        f"PlantNet identified botanical host '{plant_disp}' (Genus {pn_info['top_genus']} "
                        f"{round(pn_info['top_genus_prob']*100, 1)}%); real-time web pathology loaded below."
                    ),
                    force_unsupported=True,
                    custom_plant_name=plant_disp,
                    custom_disease_name=disease_disp,
                    extra_meta=extra_meta,
                )

            # C4b. SigLIP 54-Plant/Tree Visual-Semantic Recognition (Coconut, Mango, Neem, Bamboo, Papaya, Tea, etc.)
            if sig_confident and sig_crop not in PLANTVILLAGE_SUPPORTED_CROPS:
                elapsed_ms = int((time.perf_counter() - start_t) * 1000)
                conf_sig = round(min(0.84, 0.58 + sig_info["margin"] * 12.0), 4)
                db_match = self._resolve_db_disease_for_host(
                    image_path=image_path,
                    host_crop=sig_crop,
                    botanical_species=sig_crop,
                    available_labels=available_labels or [],
                    heuristics=heuristics,
                    sf_info=sf_info,
                    confidence_score=conf_sig,
                    confidence_threshold=confidence_threshold,
                    backend_note=vision_fallback_prefix + (
                        f"Google SigLIP Vision-Language identified '{sig_crop}' foliage "
                        f"(score {sig_info['top_score']}, margin +{sig_info['margin']}); matched with OpenCV pathology."
                    ),
                    extra_meta=extra_meta,
                    elapsed_ms=elapsed_ms,
                )
                if db_match is not None:
                    return db_match

            # C5. Standard PlantVillage Multi-Model Consensus (DINOv2 + MV2 + CG + SegFormer + SigLIP)
            force_unsupported = False
            note = vision_fallback_prefix + "Inference powered by Triple-Architecture Ensemble (DINOv2 + MobileNetV2 + CropGuard ONNX)."
            ens_top = int(np.argmax(ens_pv))
            ens_plant = parse_class_label(ONNX_IDX_TO_CLASS_LABEL[ens_top])[0]
            dino_top_plant = parse_class_label(ONNX_IDX_TO_CLASS_LABEL[int(np.argmax(probs_dino))])[0] if probs_dino is not None else ens_plant
            dino_conf = float(np.max(probs_dino)) if probs_dino is not None else 0.0
            mv2_top = int(np.argmax(probs_mv2))
            mv2_plant = parse_class_label(ONNX_IDX_TO_CLASS_LABEL[mv2_top])[0]
            cg_top = int(np.argmax(probs_cg)) if probs_cg is not None else mv2_top
            cg_plant = parse_class_label(ONNX_IDX_TO_CLASS_LABEL[cg_top])[0]

            # If SigLIP strongly identifies a PlantVillage crop while CNN ensemble disagrees without strong DINOv2 consensus
            if sig_confident and sig_crop in PLANTVILLAGE_SUPPORTED_CROPS and sig_info["margin"] >= 0.010 and ens_plant.lower() != sig_crop.lower() and dino_conf < 0.78:
                allowed = [
                    idx
                    for idx, lbl in ONNX_IDX_TO_CLASS_LABEL.items()
                    if parse_class_label(lbl)[0].lower() == sig_crop.lower()
                ]
                if allowed:
                    elapsed_ms = int((time.perf_counter() - start_t) * 1000)
                    return self._format_probability_result(
                        probs=ens_pv,
                        idx_map=ONNX_IDX_TO_CLASS_LABEL,
                        elapsed_ms=elapsed_ms,
                        heuristics=heuristics,
                        confidence_threshold=confidence_threshold,
                        unsupported_threshold=0.20,
                        backend_note=vision_fallback_prefix + f"SigLIP ({sig_crop}) + Multi-ONNX pathology classification.",
                        allowed_indices=allowed,
                        extra_meta=extra_meta,
                    )

            # Guard against out-of-distribution crops when architectures disagree and SegFormer doesn't confirm
            sf_agrees = bool(sf_info and sf_info.get("db_class_label") and parse_class_label(sf_info["db_class_label"])[0].lower() == ens_plant.lower())
            if probs_cg is not None and mv2_plant != cg_plant and not sf_agrees and dino_conf < 0.75:
                if float(ens_pv[ens_top]) < confidence_threshold:
                    force_unsupported = True
                    custom_p = f"{pn_info['top_species']}" if (pn_info and pn_info["top_genus_prob"] >= 0.08) else ""
                    note = (
                        f"Multi-model disagreement ({mv2_plant} vs {cg_plant}): Leaf may be outside the 14 PlantVillage crops "
                        "or have complex outdoor background. Real-time visual & web analysis provided below."
                    )
                    elapsed_ms = int((time.perf_counter() - start_t) * 1000)
                    return self._format_probability_result(
                        probs=ens_pv,
                        idx_map=ONNX_IDX_TO_CLASS_LABEL,
                        elapsed_ms=elapsed_ms,
                        heuristics=heuristics,
                        confidence_threshold=confidence_threshold,
                        unsupported_threshold=unsupported_threshold,
                        backend_note=note,
                        force_unsupported=True,
                        custom_plant_name=custom_p,
                        extra_meta=extra_meta,
                    )

            if sf_agrees and probs_dino is not None and dino_top_plant.lower() == ens_plant.lower():
                note = "High-confidence consensus across DINOv2 Vision Transformer, PlantDoctor SegFormer, and CNNs."

            elapsed_ms = int((time.perf_counter() - start_t) * 1000)
            return self._format_probability_result(
                probs=ens_pv,
                idx_map=ONNX_IDX_TO_CLASS_LABEL,
                elapsed_ms=elapsed_ms,
                heuristics=heuristics,
                confidence_threshold=confidence_threshold,
                unsupported_threshold=unsupported_threshold,
                backend_note=note,
                force_unsupported=force_unsupported,
                extra_meta=extra_meta,
            )

        # 3. Model not yet available
        if not demo_mode:
            return PredictionResult(
                model_ready=False,
                heuristics=heuristics,
                message=(
                    "Trained MobileNetV2 model weights were not found at "
                    f"{model_path}. Please download the PlantVillage dataset and run "
                    "`python ml/train.py`, or enable DEMO_MODE=true in .env solely for UI preview."
                ),
            )

        # 4. Clearly labelled Simulated Demo Mode
        return self._demo_preview_prediction(
            image_path=image_path,
            heuristics=heuristics,
            available_labels=available_labels or [],
            confidence_threshold=confidence_threshold,
            unsupported_threshold=unsupported_threshold,
            forced_crop=crop_clean or None,
        )

    def _demo_preview_prediction(
        self,
        image_path: str,
        heuristics: dict,
        available_labels: List[str],
        confidence_threshold: float,
        unsupported_threshold: float,
        forced_crop: Optional[str] = None,
    ) -> PredictionResult:
        """Generate a clearly labelled simulated/heuristic preview."""
        if not available_labels:
            available_labels = [
                "Tomato___Early_blight",
                "Tomato___healthy",
                "Potato___Late_blight",
                "Apple___Apple_scab",
            ]

        if heuristics.get("low_foliage_signal") and not forced_crop:
            return PredictionResult(
                model_ready=True,
                predicted_class_label="Unsupported___Non_Leaf_Image",
                predicted_plant_name="Unsupported",
                predicted_disease_name="Non-Foliage / Unsupported Subject",
                confidence_score=0.24,
                health_status="Unsupported",
                is_low_confidence=True,
                is_unsupported=True,
                is_demo_prediction=True,
                top_predictions=[],
                inference_time_ms=12,
                heuristics=heuristics,
                message="DEMO MODE: Image lacks leaf foliage features and was flagged as unsupported.",
            )

        import cv2

        bgr = cv2.imread(image_path)
        healthy_pool = [lbl for lbl in available_labels if "healthy" in lbl.lower()] or available_labels
        diseased_pool = [lbl for lbl in available_labels if "healthy" not in lbl.lower()] or available_labels

        candidate_pool = diseased_pool
        if bgr is not None:
            hsv = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2HSV)
            h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            green_ratio = float(np.mean((h >= 35) & (h <= 85) & (s >= 35) & (v >= 35)))
            lesion_ratio = float(np.mean((h >= 8) & (h <= 34) & (s >= 40) & (v >= 25) & (v <= 235)))
            if green_ratio > 0.25 and lesion_ratio < 0.08:
                candidate_pool = healthy_pool

        with open(image_path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        idx = int(digest[:8], 16) % len(candidate_pool)
        primary = candidate_pool[idx]
        alt_pool = [lbl for lbl in available_labels if lbl != primary]
        top_labels = [primary] + [
            alt_pool[(idx + offset) % len(alt_pool)] for offset in range(min(2, len(alt_pool)))
        ]
        demo_confs = [0.76, 0.16, 0.06][: len(top_labels)]
        top_predictions = []
        for lbl, c in zip(top_labels, demo_confs):
            p_name, d_name = parse_class_label(lbl)
            top_predictions.append(
                {
                    "class_label": lbl,
                    "plant_name": p_name,
                    "disease_name": d_name,
                    "confidence": c,
                }
            )

        best = top_predictions[0]
        health_status = "Healthy" if "healthy" in best["class_label"].lower() else "Diseased"
        note = (
            f"Crop-guided HSV lesion preview for {forced_crop} (no dedicated ONNX weights for {forced_crop}; verify with expert)."
            if forced_crop
            else "Simulated Demo Mode output — train MobileNetV2 on PlantVillage for real inference."
        )
        return PredictionResult(
            model_ready=True,
            predicted_class_label=best["class_label"],
            predicted_plant_name=best["plant_name"],
            predicted_disease_name=best["disease_name"],
            confidence_score=best["confidence"],
            health_status=health_status,
            is_low_confidence=best["confidence"] < confidence_threshold,
            is_unsupported=best["confidence"] < unsupported_threshold,
            is_demo_prediction=True,
            top_predictions=top_predictions,
            inference_time_ms=18,
            heuristics=heuristics,
            message=note,
        )


predictor = PlantDiseasePredictor()


def get_model_status() -> dict:
    """Return current ML model readiness and evaluation metrics summary for dashboards."""
    from utils.vision_api import get_live_vision_config

    vis_key, _, _ = get_live_vision_config(current_app.config)
    vision_ready = bool(vis_key)
    keras_ready = predictor.is_keras_available(
        current_app.config["MODEL_PATH"], current_app.config["CLASS_INDEX_PATH"]
    )
    onnx_ready = predictor.is_onnx_available(current_app.config.get("ONNX_MODEL_PATH"))
    model_ready = vision_ready or keras_ready or onnx_ready

    if vision_ready and onnx_ready:
        backend = "Vision AI + Multi-ONNX Ensemble"
    elif vision_ready:
        backend = "Vision AI API"
    elif keras_ready:
        backend = "Keras"
    elif onnx_ready:
        backend = "Multi-ONNX Ensemble"
    else:
        backend = "None"

    metrics = None
    metrics_path = current_app.config["METRICS_PATH"]
    if os.path.isfile(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = None

    return {
        "model_ready": model_ready,
        "backend": backend,
        "vision_api_configured": vision_ready,
        "demo_mode": bool(current_app.config.get("DEMO_MODE", False)),
        "model_path": (
            current_app.config["MODEL_PATH"]
            if keras_ready
            else current_app.config.get("ONNX_MODEL_PATH", current_app.config["MODEL_PATH"])
        ),
        "metrics": metrics,
    }
