"""Public homepage and authenticated user dashboard routes."""

from flask import Blueprint, render_template
from flask_login import current_user, login_required
from sqlalchemy import func

from models import db
from models.detection import DetectionHistory
from models.disease import Disease, Plant
from models.user import User
from ml.predict import get_model_status

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
def index():
    """Public homepage displaying live database statistics and supported crops."""
    plants = Plant.query.filter_by(is_active=True).order_by(Plant.name.asc()).all()
    total_scans = DetectionHistory.query.count()
    total_users = User.query.count()
    total_diseases = Disease.query.filter_by(is_healthy=False).count()
    healthy_scans = DetectionHistory.query.filter_by(health_status="Healthy").count()
    diseased_scans = DetectionHistory.query.filter_by(health_status="Diseased").count()
    model_status = get_model_status()

    stats = {
        "total_plants": len(plants),
        "total_diseases": total_diseases,
        "total_classes": Disease.query.count(),
        "total_scans": total_scans,
        "total_users": total_users,
        "healthy_scans": healthy_scans,
        "diseased_scans": diseased_scans,
    }
    return render_template(
        "index.html",
        plants=plants,
        stats=stats,
        model_status=model_status,
    )


@dashboard_bp.route("/about")
def about():
    """Architecture, MobileNetV2 pipeline, and academic project overview page."""
    model_status = get_model_status()
    return render_template("about.html", model_status=model_status)


@dashboard_bp.route("/dashboard")
@login_required
def user_dashboard():
    """Authenticated user analytics dashboard with real scan statistics and charts."""
    user_scans = DetectionHistory.query.filter_by(user_id=current_user.id)
    total_scans = user_scans.count()
    healthy_count = user_scans.filter_by(health_status="Healthy").count()
    diseased_count = user_scans.filter_by(health_status="Diseased").count()
    low_conf_count = user_scans.filter(
        (DetectionHistory.is_low_confidence.is_(True))
        | (DetectionHistory.is_unsupported.is_(True))
    ).count()

    recent_detections = (
        user_scans.order_by(DetectionHistory.detected_at.desc()).limit(6).all()
    )

    crop_rows = (
        db.session.query(
            DetectionHistory.predicted_plant_name,
            func.count(DetectionHistory.id),
        )
        .filter(DetectionHistory.user_id == current_user.id)
        .group_by(DetectionHistory.predicted_plant_name)
        .order_by(func.count(DetectionHistory.id).desc())
        .all()
    )
    crop_labels = [row[0] for row in crop_rows]
    crop_counts = [int(row[1]) for row in crop_rows]

    status_counts = {
        "Healthy": healthy_count,
        "Diseased": diseased_count,
        "Review / Low Confidence": low_conf_count,
    }

    model_status = get_model_status()
    return render_template(
        "dashboard.html",
        total_scans=total_scans,
        healthy_count=healthy_count,
        diseased_count=diseased_count,
        low_conf_count=low_conf_count,
        recent_detections=recent_detections,
        crop_labels=crop_labels,
        crop_counts=crop_counts,
        status_counts=status_counts,
        model_status=model_status,
    )
