"""Leaf upload, ML inference, REST API detection, result view, and feedback routes."""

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
from ml.preprocess import analyze_leaf_visual_pathology
from utils.image_validator import ImageValidationError, validate_and_save_image
from utils.prevention_engine import build_prevention_plan
from utils.security import log_event

detection_bp = Blueprint("detection", __name__)


def _generate_detection_code() -> str:
    """Create unique readable detection reference ID."""
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    rand_part = uuid.uuid4().hex[:6].upper()
    return f"DET-{date_part}-{rand_part}"


def _run_detection_pipeline(
    file_storage,
    allow_demo_override: bool = False,
    selected_crop: str | None = None,
):
    """Validate uploaded leaf image, run ML prediction, and persist DB record."""
    saved_info = validate_and_save_image(
        file_storage=file_storage,
        upload_folder=current_app.config["UPLOAD_FOLDER"],
        allowed_extensions=current_app.config["ALLOWED_EXTENSIONS"],
        max_bytes=current_app.config["MAX_CONTENT_LENGTH"],
    )

    available_labels = [d.class_label for d in Disease.query.all()]
    pred = predictor.predict(
        image_path=saved_info.file_path,
        model_path=current_app.config["MODEL_PATH"],
        class_index_path=current_app.config["CLASS_INDEX_PATH"],
        confidence_threshold=current_app.config["CONFIDENCE_THRESHOLD"],
        unsupported_threshold=current_app.config["UNSUPPORTED_THRESHOLD"],
        demo_mode=bool(current_app.config.get("DEMO_MODE", False) or allow_demo_override),
        available_labels=available_labels,
        onnx_model_path=current_app.config.get("ONNX_MODEL_PATH"),
        cropguard_onnx_path=current_app.config.get("CROPGUARD_ONNX_PATH"),
        banana_onnx_path=current_app.config.get("BANANA_ONNX_PATH"),
        banana_classes_path=current_app.config.get("BANANA_CLASSES_PATH"),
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
        allow_demo = request.form.get("use_demo_mode") == "1"
        selected_crop = request.form.get("selected_crop", "").strip()
        try:
            detection, pred = _run_detection_pipeline(
                file_storage,
                allow_demo_override=allow_demo,
                selected_crop=selected_crop,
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


@detection_bp.route("/api/detect", methods=["POST"])
@login_required
def api_detect():
    """REST API endpoint returning JSON plant disease inference results."""
    file_storage = request.files.get("leaf_image")
    selected_crop = request.form.get("selected_crop", "").strip()
    try:
        detection, pred = _run_detection_pipeline(file_storage, selected_crop=selected_crop)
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

    visual_analysis = {}
    if detection.uploaded_image and os.path.exists(detection.uploaded_image.file_path):
        visual_analysis = analyze_leaf_visual_pathology(detection.uploaded_image.file_path)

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
    pred = predictor.predict(
        image_path=detection.uploaded_image.file_path,
        model_path=current_app.config["MODEL_PATH"],
        class_index_path=current_app.config["CLASS_INDEX_PATH"],
        confidence_threshold=current_app.config["CONFIDENCE_THRESHOLD"],
        unsupported_threshold=current_app.config["UNSUPPORTED_THRESHOLD"],
        demo_mode=bool(current_app.config.get("DEMO_MODE", False)),
        available_labels=available_labels,
        onnx_model_path=current_app.config.get("ONNX_MODEL_PATH"),
        cropguard_onnx_path=current_app.config.get("CROPGUARD_ONNX_PATH"),
        banana_onnx_path=current_app.config.get("BANANA_ONNX_PATH"),
        banana_classes_path=current_app.config.get("BANANA_CLASSES_PATH"),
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
