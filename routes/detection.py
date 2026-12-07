"""Leaf upload, ML inference, REST API detection, result view, and feedback routes."""

import base64
import json
import os
import uuid
from datetime import datetime, timezone

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from flask_login import current_user, login_required

from models import db
from models.detection import DetectionHistory, Feedback, UploadedImage
from models.disease import Disease, Plant
from ml.predict import get_model_status, predictor
from utils.image_validator import (
    FORMAT_TO_EXT,
    FORMAT_TO_MIME,
    ImageValidationError,
    decode_data_uri_bytes,
    fetch_image_bytes_from_url,
    normalize_image_bytes_to_clean_payload,
    save_validated_image_bytes,
    validate_and_save_image,
)
from utils.live_research import build_detection_visual_context, fetch_realtime_online_agronomy
from utils.prevention_engine import build_prevention_plan
from utils.security import log_event

detection_bp = Blueprint("detection", __name__)


def _generate_detection_code() -> str:
    """Create unique readable detection reference ID."""
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    rand_part = uuid.uuid4().hex[:6].upper()
    return f"DET-{date_part}-{rand_part}"


def _predict_with_app_config(
    image_path: str,
    available_labels: list[str],
    allow_demo_override: bool = False,
    selected_crop: str | None = None,
):
    """Run multi-model prediction using all configured Flask model paths and live Vision API key."""
    from utils.vision_api import get_live_vision_config

    cfg = current_app.config
    vis_key, vis_url, vis_model = get_live_vision_config(cfg)
    return predictor.predict(
        image_path=image_path,
        model_path=cfg["MODEL_PATH"],
        class_index_path=cfg["CLASS_INDEX_PATH"],
        confidence_threshold=cfg["CONFIDENCE_THRESHOLD"],
        unsupported_threshold=cfg["UNSUPPORTED_THRESHOLD"],
        demo_mode=bool(cfg.get("DEMO_MODE", False) or allow_demo_override),
        available_labels=available_labels,
        onnx_model_path=cfg.get("ONNX_MODEL_PATH"),
        cropguard_onnx_path=cfg.get("CROPGUARD_ONNX_PATH"),
        banana_onnx_path=cfg.get("BANANA_ONNX_PATH"),
        banana_classes_path=cfg.get("BANANA_CLASSES_PATH"),
        selected_crop=selected_crop,
        dinov2_onnx_path=cfg.get("DINOV2_ONNX_PATH"),
        plantnet_onnx_path=cfg.get("PLANTNET_ONNX_PATH"),
        plantnet_labels_path=cfg.get("PLANTNET_LABELS_PATH"),
        segformer_onnx_path=cfg.get("SEGFORMER_ONNX_PATH"),
        segformer_labels_path=cfg.get("SEGFORMER_LABELS_PATH"),
        siglip_vision_path=cfg.get("SIGLIP_VISION_ONNX_PATH"),
        siglip_embeds_path=cfg.get("SIGLIP_EMBEDS_PATH"),
        vision_api_key=vis_key,
        vision_api_base_url=vis_url,
        vision_api_model=vis_model,
    )


def _run_detection_pipeline(
    file_storage,
    allow_demo_override: bool = False,
    selected_crop: str | None = None,
    image_url: str | None = None,
):
    """Validate uploaded or pasted/URL leaf image, run ML prediction, and persist DB record."""
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    max_bytes = current_app.config["MAX_CONTENT_LENGTH"]

    if file_storage and file_storage.filename:
        saved_info = validate_and_save_image(
            file_storage=file_storage,
            upload_folder=upload_folder,
            allowed_extensions=current_app.config["ALLOWED_EXTENSIONS"],
            max_bytes=max_bytes,
        )
    elif image_url and image_url.strip():
        clean_src = image_url.strip()
        if clean_src.startswith("data:image/"):
            raw_bytes, name = decode_data_uri_bytes(clean_src, max_bytes=max_bytes)
        else:
            raw_bytes, name = fetch_image_bytes_from_url(clean_src, max_bytes=max_bytes)
        saved_info = save_validated_image_bytes(
            raw_bytes=raw_bytes,
            original_name=name,
            upload_folder=upload_folder,
            max_bytes=max_bytes,
        )
    else:
        saved_info = validate_and_save_image(
            file_storage=file_storage,
            upload_folder=upload_folder,
            allowed_extensions=current_app.config["ALLOWED_EXTENSIONS"],
            max_bytes=max_bytes,
        )

    available_labels = [d.class_label for d in Disease.query.all()]
    pred = _predict_with_app_config(
        image_path=saved_info.file_path,
        available_labels=available_labels,
        allow_demo_override=allow_demo_override,
        selected_crop=selected_crop,
    )

    if not pred.model_ready:
        # Remove temporary uploaded file if model isn't trained and demo mode is disabled
        if os.path.exists(saved_info.file_path):
            os.remove(saved_info.file_path)
        return None, pred

    uploaded_img = UploadedImage(
        user_id=current_user.id,
        original_filename=saved_info.original_filename,
        stored_filename=saved_info.stored_filename,
        file_path=saved_info.file_path,
        mime_type=saved_info.mime_type,
        file_size_bytes=saved_info.file_size_bytes,
        width=saved_info.width,
        height=saved_info.height,
        sha256_hash=saved_info.sha256_hash,
    )
    db.session.add(uploaded_img)
    db.session.flush()

    disease_obj = Disease.query.filter_by(class_label=pred.predicted_class_label).first()
    plant_obj = (
        disease_obj.plant
        if disease_obj
        else Plant.query.filter_by(name=pred.predicted_plant_name).first()
    )

    detection = DetectionHistory(
        detection_code=_generate_detection_code(),
        user_id=current_user.id,
        uploaded_image_id=uploaded_img.id,
        plant_id=plant_obj.id if plant_obj else None,
        disease_id=disease_obj.id if disease_obj else None,
        predicted_class_label=pred.predicted_class_label,
        predicted_plant_name=(
            plant_obj.name if plant_obj else pred.predicted_plant_name
        ),
        predicted_disease_name=(
            disease_obj.name if disease_obj else pred.predicted_disease_name
        ),
        confidence_score=pred.confidence_score,
        health_status=pred.health_status,
        is_low_confidence=pred.is_low_confidence,
        is_unsupported=pred.is_unsupported,
        is_demo_prediction=pred.is_demo_prediction,
        top_predictions_json=json.dumps(pred.top_predictions),
        inference_time_ms=pred.inference_time_ms,
        notes=pred.message or None,
    )
    db.session.add(detection)
    db.session.commit()

    log_event(
        action="DISEASE_DETECT",
        entity_type="detection_history",
        entity_id=detection.id,
        details=(
            f"{detection.detection_code}: {detection.predicted_class_label} "
            f"({detection.confidence_percent:.2f}%)"
            + (" [DEMO]" if detection.is_demo_prediction else "")
        ),
    )
    return detection, pred


@detection_bp.route("/detect", methods=["GET", "POST"])
@login_required
def detect():
    """Leaf image upload interface and detection trigger."""
    model_status = get_model_status()
    plants = Plant.query.filter_by(is_active=True).order_by(Plant.name.asc()).all()

    if request.method == "POST":
        file_storage = request.files.get("leaf_image")
        image_url = request.form.get("image_url", "").strip()
        allow_demo = request.form.get("use_demo_mode") == "1"
        selected_crop = request.form.get("selected_crop", "").strip()
        try:
            detection, pred = _run_detection_pipeline(
                file_storage,
                allow_demo_override=allow_demo,
                selected_crop=selected_crop,
                image_url=image_url,
            )
        except ImageValidationError as exc:
            log_event(
                action="INVALID_IMAGE_UPLOAD",
                entity_type="upload",
                details=str(exc),
                status="WARNING",
            )
            flash(str(exc), "danger")
            return render_template("detect.html", model_status=model_status, plants=plants)

        if not pred.model_ready:
            flash(pred.message, "warning")
            return render_template(
                "detect.html",
                model_status=model_status,
                plants=plants,
                setup_required=True,
                setup_message=pred.message,
            )

        return redirect(url_for("detection.view_result", detection_code=detection.detection_code))

    return render_template("detect.html", model_status=model_status, plants=plants)


@detection_bp.route("/api/fetch-web-image", methods=["POST"])
@login_required
def api_fetch_web_image():
    """Fetch a public Google/website image URL or data URI safely and return normalized image preview."""
    payload = request.get_json(silent=True) or {}
    raw_url = (payload.get("url") or request.form.get("url") or "").strip()
    if not raw_url:
        return jsonify({"ok": False, "error": "Please paste an image URL first."}), 400

    max_bytes = current_app.config["MAX_CONTENT_LENGTH"]
    try:
        if raw_url.startswith("data:image/"):
            raw_bytes, name = decode_data_uri_bytes(raw_url, max_bytes=max_bytes)
        else:
            raw_bytes, name = fetch_image_bytes_from_url(raw_url, max_bytes=max_bytes)

        clean_bytes, output_fmt, width, height = normalize_image_bytes_to_clean_payload(
            raw_bytes, max_bytes=max_bytes
        )
    except ImageValidationError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    mime_type = FORMAT_TO_MIME[output_fmt]
    safe_ext = FORMAT_TO_EXT[output_fmt]
    base_name = os.path.splitext(name)[0] or "web_leaf"
    filename = f"{base_name}.{safe_ext}"
    b64 = base64.b64encode(clean_bytes).decode("ascii")
    return jsonify(
        {
            "ok": True,
            "filename": filename,
            "mime_type": mime_type,
            "width": width,
            "height": height,
            "size_bytes": len(clean_bytes),
            "data_url": f"data:{mime_type};base64,{b64}",
        }
    )


@detection_bp.route("/api/detect", methods=["POST"])
@login_required
def api_detect():
    """REST API endpoint returning JSON plant disease inference results."""
    file_storage = request.files.get("leaf_image")
    image_url = request.form.get("image_url", "").strip()
    selected_crop = request.form.get("selected_crop", "").strip()
    try:
        detection, pred = _run_detection_pipeline(
            file_storage, selected_crop=selected_crop, image_url=image_url
        )
    except ImageValidationError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    if not pred.model_ready:
        return jsonify({"ok": False, "model_ready": False, "error": pred.message}), 503

    return jsonify(
        {
            "ok": True,
            "detection_code": detection.detection_code,
            "plant": detection.predicted_plant_name,
            "disease": detection.predicted_disease_name,
            "class_label": detection.predicted_class_label,
            "confidence": detection.confidence_score,
            "confidence_percent": detection.confidence_percent,
            "health_status": detection.health_status,
            "is_low_confidence": detection.is_low_confidence,
            "is_unsupported": detection.is_unsupported,
            "is_demo_prediction": detection.is_demo_prediction,
            "top_predictions": detection.top_predictions,
            "inference_time_ms": detection.inference_time_ms,
            "result_url": url_for(
                "detection.view_result", detection_code=detection.detection_code
            ),
        }
    )


@detection_bp.route("/result/<string:detection_code>")
@login_required
def view_result(detection_code: str):
    """Display comprehensive disease prediction, symptoms, causes, and treatment plan."""
    detection = DetectionHistory.query.filter_by(detection_code=detection_code).first_or_404()
    if detection.user_id != current_user.id and not current_user.is_admin:
        abort(403)

    existing_feedback = Feedback.query.filter_by(
        detection_id=detection.id, user_id=current_user.id
    ).first()
    plants = Plant.query.filter_by(is_active=True).order_by(Plant.name.asc()).all()

    candidate_diseases = []
    for item in detection.top_predictions:
        d_match = Disease.query.filter_by(class_label=item.get("class_label", "")).first()
        if d_match and d_match not in candidate_diseases:
            candidate_diseases.append(d_match)

    is_testing = bool(current_app.config.get("TESTING", False))
    visual_analysis = build_detection_visual_context(detection, fetch_live=not is_testing)

    online_data = None
    if not is_testing:
        top0 = detection.top_predictions[0] if detection.top_predictions else {}
        bot_species = (top0.get("botanical_species") or "").strip()
        if detection.disease and detection.disease.plant:
            bot_species = detection.disease.plant.scientific_name or bot_species
        sci_pathogen = detection.disease.scientific_name if detection.disease and detection.disease.scientific_name else ""
        online_data = fetch_realtime_online_agronomy(
            plant_name=detection.predicted_plant_name,
            disease_name=detection.predicted_disease_name,
            botanical_species=bot_species,
            scientific_pathogen=sci_pathogen,
            is_healthy=(detection.health_status == "Healthy"),
        )

    prevention_plan = build_prevention_plan(
        disease=detection.disease, visual_analysis=visual_analysis
    )

    return render_template(
        "result.html",
        detection=detection,
        disease=detection.disease,
        existing_feedback=existing_feedback,
        plants=plants,
        candidate_diseases=candidate_diseases,
        visual_analysis=visual_analysis,
        prevention_plan=prevention_plan,
        online_data=online_data,
    )


@detection_bp.route("/result/<string:detection_code>/reanalyze", methods=["POST"])
@login_required
def reanalyze_with_crop(detection_code: str):
    """Re-run inference on an already uploaded image using a user-selected crop."""
    detection = DetectionHistory.query.filter_by(detection_code=detection_code).first_or_404()
    if detection.user_id != current_user.id and not current_user.is_admin:
        abort(403)

    selected_crop = request.form.get("selected_crop", "").strip()
    if not selected_crop or not detection.uploaded_image or not os.path.exists(detection.uploaded_image.file_path):
        flash("Please choose a crop to re-analyze this image.", "warning")
        return redirect(url_for("detection.view_result", detection_code=detection_code))

    available_labels = [d.class_label for d in Disease.query.all()]
    pred = _predict_with_app_config(
        image_path=detection.uploaded_image.file_path,
        available_labels=available_labels,
        selected_crop=selected_crop,
    )

    disease_obj = Disease.query.filter_by(class_label=pred.predicted_class_label).first()
    plant_obj = (
        disease_obj.plant
        if disease_obj
        else Plant.query.filter_by(name=pred.predicted_plant_name).first()
    )

    detection.plant_id = plant_obj.id if plant_obj else None
    detection.disease_id = disease_obj.id if disease_obj else None
    detection.predicted_class_label = pred.predicted_class_label
    detection.predicted_plant_name = plant_obj.name if plant_obj else pred.predicted_plant_name
    detection.predicted_disease_name = disease_obj.name if disease_obj else pred.predicted_disease_name
    detection.confidence_score = pred.confidence_score
    detection.health_status = pred.health_status
    detection.is_low_confidence = pred.is_low_confidence
    detection.is_unsupported = pred.is_unsupported
    detection.is_demo_prediction = pred.is_demo_prediction
    detection.top_predictions_json = json.dumps(pred.top_predictions)
    detection.inference_time_ms = pred.inference_time_ms
    detection.notes = pred.message or None
    db.session.commit()

    log_event(
        action="DISEASE_REANALYZE",
        entity_type="detection_history",
        entity_id=detection.id,
        details=f"Re-analyzed {detection.detection_code} as {selected_crop} -> {detection.predicted_disease_name}",
    )
    flash(f"Updated diagnosis using {selected_crop} classifier.", "success")
    return redirect(url_for("detection.view_result", detection_code=detection_code))


@detection_bp.route("/result/<string:detection_code>/feedback", methods=["POST"])
@login_required
def submit_feedback(detection_code: str):
    """Record user feedback on prediction accuracy and helpfulness."""
    detection = DetectionHistory.query.filter_by(detection_code=detection_code).first_or_404()
    if detection.user_id != current_user.id and not current_user.is_admin:
        abort(403)

    try:
        rating = int(request.form.get("rating", "5"))
    except ValueError:
        rating = 5
    rating = max(1, min(5, rating))

    accurate_raw = request.form.get("is_accurate")
    is_accurate = None
    if accurate_raw == "yes":
        is_accurate = True
    elif accurate_raw == "no":
        is_accurate = False

    comments = request.form.get("comments", "").strip()[:1000]

    fb = Feedback.query.filter_by(
        detection_id=detection.id, user_id=current_user.id
    ).first()
    if fb:
        fb.rating = rating
        fb.is_accurate = is_accurate
        fb.comments = comments or None
    else:
        fb = Feedback(
            user_id=current_user.id,
            detection_id=detection.id,
            rating=rating,
            is_accurate=is_accurate,
            comments=comments or None,
        )
        db.session.add(fb)

    db.session.commit()
    log_event(
        action="FEEDBACK_SUBMITTED",
        entity_type="detection_history",
        entity_id=detection.id,
        details=f"Rating {rating}/5 on {detection.detection_code}",
    )
    flash("Thank you! Your feedback helps improve diagnostic quality.", "success")
    return redirect(url_for("detection.view_result", detection_code=detection.detection_code))


@detection_bp.route("/uploads/<path:filename>")
@login_required
def serve_uploaded_image(filename: str):
    """Serve uploaded leaf images securely to owner or administrator only."""
    img_record = UploadedImage.query.filter_by(stored_filename=filename).first_or_404()
    if img_record.user_id != current_user.id and not current_user.is_admin:
        abort(403)
    return send_from_directory(current_app.config["UPLOAD_FOLDER"], img_record.stored_filename)
