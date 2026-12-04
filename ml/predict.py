"""Model loading and real-time plant disease inference service."""

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from flask import current_app

from ml.preprocess import (
    check_leaf_visual_heuristics,
    parse_class_label,
    preprocess_image_for_mobilenet,
)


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
    """Thread-safe lazy loader and predictor for the trained MobileNetV2 Keras model."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._class_indices: dict[int, str] = {}
        self._loaded_model_path: Optional[str] = None

    def is_model_available(self, model_path: str, class_index_path: str) -> bool:
        """Check whether trained weights and class map exist on disk."""
        return os.path.isfile(model_path) and os.path.isfile(class_index_path)

    def _ensure_loaded(self, model_path: str, class_index_path: str) -> None:
        """Load Keras model and class index map once into memory."""
        if self._model is not None and self._loaded_model_path == model_path:
            return

        with self._lock:
            if self._model is not None and self._loaded_model_path == model_path:
                return
            import tensorflow as tf  # Lazy import so lightweight CLI scripts stay fast

            self._model = tf.keras.models.load_model(model_path)
            with open(class_index_path, "r", encoding="utf-8") as f:
                raw_map = json.load(f)
            self._class_indices = {int(k): v for k, v in raw_map.items()}
            self._loaded_model_path = model_path

    def predict(
        self,
        image_path: str,
        model_path: str,
        class_index_path: str,
        confidence_threshold: float = 0.60,
        unsupported_threshold: float = 0.35,
        demo_mode: bool = False,
        available_labels: Optional[List[str]] = None,
    ) -> PredictionResult:
        """Run preprocessing, visual leaf checks, and MobileNetV2 inference."""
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

        # If real trained model weights exist, ALWAYS use real TensorFlow inference
        if self.is_model_available(model_path, class_index_path):
            start_t = time.perf_counter()
            self._ensure_loaded(model_path, class_index_path)
            batch_tensor = preprocess_image_for_mobilenet(image_path)
            probs = self._model.predict(batch_tensor, verbose=0)[0]
            elapsed_ms = int((time.perf_counter() - start_t) * 1000)

            top_indices = np.argsort(probs)[::-1][:3]
            top_predictions = []
            for idx in top_indices:
                lbl = self._class_indices.get(int(idx), f"Class_{idx}")
                p_name, d_name = parse_class_label(lbl)
                top_predictions.append(
                    {
                        "class_label": lbl,
                        "plant_name": p_name,
                        "disease_name": d_name,
                        "confidence": round(float(probs[idx]), 4),
                    }
                )

            best = top_predictions[0]
            conf = best["confidence"]
            is_unsupported = (
                conf < unsupported_threshold
                or bool(heuristics.get("low_foliage_signal") and conf < 0.70)
            )
            is_low_conf = conf < confidence_threshold or is_unsupported

            if is_unsupported:
                health_status = "Unsupported"
            elif "healthy" in best["class_label"].lower():
                health_status = "Healthy"
            else:
                health_status = "Diseased"

            return PredictionResult(
                model_ready=True,
                predicted_class_label=best["class_label"],
                predicted_plant_name=best["plant_name"],
                predicted_disease_name=best["disease_name"],
                confidence_score=conf,
                health_status=health_status,
                is_low_confidence=is_low_conf,
                is_unsupported=is_unsupported,
                is_demo_prediction=False,
                top_predictions=top_predictions,
                inference_time_ms=elapsed_ms,
                heuristics=heuristics,
            )

        # Model not yet trained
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

        # Clearly labelled Simulated Demo Mode (deterministic, never disguised as real ML)
        return self._demo_preview_prediction(
            image_path=image_path,
            heuristics=heuristics,
            available_labels=available_labels or [],
            confidence_threshold=confidence_threshold,
            unsupported_threshold=unsupported_threshold,
        )

    def _demo_preview_prediction(
        self,
        image_path: str,
        heuristics: dict,
        available_labels: List[str],
        confidence_threshold: float,
        unsupported_threshold: float,
    ) -> PredictionResult:
        """Generate a clearly labelled simulated preview ONLY when DEMO_MODE=true."""
        if not available_labels:
            available_labels = [
                "Tomato___Early_blight",
                "Tomato___healthy",
                "Potato___Late_blight",
                "Apple___Apple_scab",
            ]

        if heuristics.get("low_foliage_signal"):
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

        with open(image_path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        idx = int(digest[:8], 16) % len(available_labels)
        top_labels = [
            available_labels[(idx + offset) % len(available_labels)] for offset in range(3)
        ]
        demo_confs = [0.78, 0.14, 0.05]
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
            message="Simulated Demo Mode output — train MobileNetV2 on PlantVillage for real inference.",
        )


predictor = PlantDiseasePredictor()


def get_model_status() -> dict:
    """Return current ML model readiness and evaluation metrics summary for dashboards."""
    model_ready = predictor.is_model_available(
        current_app.config["MODEL_PATH"], current_app.config["CLASS_INDEX_PATH"]
    )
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
        "demo_mode": bool(current_app.config.get("DEMO_MODE", False)),
        "model_path": current_app.config["MODEL_PATH"],
        "metrics": metrics,
    }
