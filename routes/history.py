"""Detection history listing, PDF report download, and record deletion routes."""

import os
from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import current_user, login_required

from models import db
from models.detection import DetectionHistory
from models.disease import Plant
from utils.pdf_generator import generate_detection_pdf
from utils.security import log_event

history_bp = Blueprint("history", __name__)


@history_bp.route("/history")
@login_required
def list_history():
    """Display user's detection history with crop, status, and keyword filters."""
    plant_filter = request.args.get("plant", "").strip()
    status_filter = request.args.get("status", "").strip()
    query_text = request.args.get("q", "").strip()
    page = max(1, request.args.get("page", 1, type=int))

    q = DetectionHistory.query.filter_by(user_id=current_user.id)
    if plant_filter:
        q = q.filter(DetectionHistory.predicted_plant_name == plant_filter)
    if status_filter:
        q = q.filter(DetectionHistory.health_status == status_filter)
    if query_text:
        like_pat = f"%{query_text}%"
        q = q.filter(
            (DetectionHistory.detection_code.ilike(like_pat))
            | (DetectionHistory.predicted_disease_name.ilike(like_pat))
            | (DetectionHistory.predicted_plant_name.ilike(like_pat))
        )

    pagination = q.order_by(DetectionHistory.detected_at.desc()).paginate(
        page=page, per_page=10, error_out=False
    )
    plants = Plant.query.order_by(Plant.name.asc()).all()

    return render_template(
        "history.html",
        detections=pagination.items,
        pagination=pagination,
        plants=plants,
        plant_filter=plant_filter,
        status_filter=status_filter,
        query_text=query_text,
    )


@history_bp.route("/history/<string:detection_code>/report")
@login_required
def download_report(detection_code: str):
    """Generate and stream a downloadable PDF diagnostic report."""
    detection = DetectionHistory.query.filter_by(detection_code=detection_code).first_or_404()
    if detection.user_id != current_user.id and not current_user.is_admin:
        abort(403)

    report_filename = f"{detection.detection_code}_report.pdf"
    report_path = os.path.join(current_app.config["REPORT_FOLDER"], report_filename)
    generate_detection_pdf(detection, report_path)

    log_event(
        action="REPORT_DOWNLOAD",
        entity_type="detection_history",
        entity_id=detection.id,
        details=f"Generated PDF report {report_filename}",
    )

    return send_file(
        report_path,
        as_attachment=True,
        download_name=report_filename,
        mimetype="application/pdf",
    )


@history_bp.route("/history/<string:detection_code>/delete", methods=["POST"])
@login_required
def delete_history(detection_code: str):
    """Delete user's detection history record along with stored image and PDF."""
    detection = DetectionHistory.query.filter_by(detection_code=detection_code).first_or_404()
    if detection.user_id != current_user.id and not current_user.is_admin:
        abort(403)

    uploaded_img = detection.uploaded_image
    report_path = os.path.join(
        current_app.config["REPORT_FOLDER"], f"{detection.detection_code}_report.pdf"
    )
    det_id = detection.id
    det_code = detection.detection_code

    db.session.delete(detection)
    if uploaded_img:
        img_path = uploaded_img.file_path
        db.session.delete(uploaded_img)
        if img_path and os.path.exists(img_path):
            try:
                os.remove(img_path)
            except OSError:
                pass
    if os.path.exists(report_path):
        try:
            os.remove(report_path)
        except OSError:
            pass

    db.session.commit()
    log_event(
        action="HISTORY_DELETED",
        entity_type="detection_history",
        entity_id=det_id,
        details=f"Deleted detection record {det_code}",
    )
    flash(f"Detection record {det_code} has been deleted.", "success")
    return redirect(url_for("history.list_history"))
