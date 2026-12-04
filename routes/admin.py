"""Administrator dashboard, user/plant/disease management, detections, and audit logs."""

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user
from sqlalchemy import func

from models import db
from models.detection import DetectionHistory, Feedback, SystemLog
from models.disease import Disease, DiseaseSymptom, DiseaseTreatment, Plant
from models.user import Role, User
from ml.predict import get_model_status
from utils.security import admin_required, log_event

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.route("/")
@admin_required
def admin_dashboard():
    """Admin system overview with database metrics, charts, and recent audit activity."""
    total_users = User.query.count()
    active_users = User.query.filter_by(is_active=True).count()
    total_scans = DetectionHistory.query.count()
    healthy_scans = DetectionHistory.query.filter_by(health_status="Healthy").count()
    diseased_scans = DetectionHistory.query.filter_by(health_status="Diseased").count()
    total_plants = Plant.query.count()
    total_diseases = Disease.query.count()
    avg_rating = db.session.query(func.avg(Feedback.rating)).scalar()

    disease_dist_rows = (
        db.session.query(
            DetectionHistory.predicted_disease_name,
            func.count(DetectionHistory.id),
        )
        .group_by(DetectionHistory.predicted_disease_name)
        .order_by(func.count(DetectionHistory.id).desc())
        .limit(8)
        .all()
    )
    crop_dist_rows = (
        db.session.query(
            DetectionHistory.predicted_plant_name,
            func.count(DetectionHistory.id),
        )
        .group_by(DetectionHistory.predicted_plant_name)
        .order_by(func.count(DetectionHistory.id).desc())
        .all()
    )

    recent_detections = (
        DetectionHistory.query.order_by(DetectionHistory.detected_at.desc()).limit(6).all()
    )
    recent_logs = SystemLog.query.order_by(SystemLog.created_at.desc()).limit(10).all()
    model_status = get_model_status()

    return render_template(
        "admin/dashboard.html",
        total_users=total_users,
        active_users=active_users,
        total_scans=total_scans,
        healthy_scans=healthy_scans,
        diseased_scans=diseased_scans,
        total_plants=total_plants,
        total_diseases=total_diseases,
        avg_rating=round(float(avg_rating), 2) if avg_rating else None,
        disease_labels=[r[0] for r in disease_dist_rows],
        disease_counts=[int(r[1]) for r in disease_dist_rows],
        crop_labels=[r[0] for r in crop_dist_rows],
        crop_counts=[int(r[1]) for r in crop_dist_rows],
        recent_detections=recent_detections,
        recent_logs=recent_logs,
        model_status=model_status,
    )


@admin_bp.route("/users")
@admin_required
def manage_users():
    """List and manage registered user accounts."""
    users = User.query.order_by(User.created_at.desc()).all()
    return render_template("admin/users.html", users=users)


@admin_bp.route("/users/<int:user_id>/toggle-status", methods=["POST"])
@admin_required
def toggle_user_status(user_id: int):
    """Activate or deactivate a user account."""
    user = db.get_or_404(User, user_id)
    if user.id == current_user.id:
        flash("You cannot deactivate your own active administrator session.", "warning")
        return redirect(url_for("admin.manage_users"))

    user.is_active = not user.is_active
    db.session.commit()
    state = "activated" if user.is_active else "deactivated"
    log_event(
        action="ADMIN_USER_STATUS",
        entity_type="user",
        entity_id=user.id,
        details=f"Administrator {state} account {user.email}",
    )
    flash(f"User {user.email} has been {state}.", "success")
    return redirect(url_for("admin.manage_users"))


@admin_bp.route("/users/<int:user_id>/toggle-role", methods=["POST"])
@admin_required
def toggle_user_role(user_id: int):
    """Promote user to admin or demote to standard user."""
    user = db.get_or_404(User, user_id)
    if user.id == current_user.id:
        flash("You cannot change your own role while logged in.", "warning")
        return redirect(url_for("admin.manage_users"))

    target_role_name = "user" if user.is_admin else "admin"
    target_role = Role.query.filter_by(name=target_role_name).first_or_404()
    user.role_id = target_role.id
    db.session.commit()
    log_event(
        action="ADMIN_USER_ROLE",
        entity_type="user",
        entity_id=user.id,
        details=f"Changed {user.email} role to {target_role_name}",
    )
    flash(f"Updated {user.email} role to {target_role_name}.", "success")
    return redirect(url_for("admin.manage_users"))


@admin_bp.route("/plants", methods=["GET", "POST"])
@admin_required
def manage_plants():
    """View, add, or toggle supported plant categories."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        sci_name = request.form.get("scientific_name", "").strip()
        category = request.form.get("category", "Crop").strip()
        description = request.form.get("description", "").strip()

        if not name or not description:
            flash("Plant name and description are required.", "danger")
        elif Plant.query.filter_by(name=name).first():
            flash(f"Plant '{name}' already exists.", "warning")
        else:
            p = Plant(
                name=name[:100],
                scientific_name=sci_name[:150] or None,
                category=category[:60],
                description=description,
                is_active=True,
            )
            db.session.add(p)
            db.session.commit()
            log_event(
                action="ADMIN_ADD_PLANT",
                entity_type="plant",
                entity_id=p.id,
                details=f"Added plant category: {p.name}",
            )
            flash(f"Plant '{p.name}' added successfully.", "success")
        return redirect(url_for("admin.manage_plants"))

    plants = Plant.query.order_by(Plant.name.asc()).all()
    return render_template("admin/plants.html", plants=plants)


@admin_bp.route("/plants/<int:plant_id>/toggle", methods=["POST"])
@admin_required
def toggle_plant(plant_id: int):
    """Enable or disable a supported plant category."""
    plant = db.get_or_404(Plant, plant_id)
    plant.is_active = not plant.is_active
    db.session.commit()
    log_event(
        action="ADMIN_TOGGLE_PLANT",
        entity_type="plant",
        entity_id=plant.id,
        details=f"Set plant {plant.name} active={plant.is_active}",
    )
    flash(f"Plant '{plant.name}' status updated.", "success")
    return redirect(url_for("admin.manage_plants"))


@admin_bp.route("/diseases", methods=["GET", "POST"])
@admin_required
def manage_diseases():
    """Manage disease knowledge database records."""
    if request.method == "POST":
        plant_id = request.form.get("plant_id", type=int)
        class_label = request.form.get("class_label", "").strip()
        name = request.form.get("name", "").strip()
        scientific_name = request.form.get("scientific_name", "").strip()
        disease_category = request.form.get("disease_category", "Fungal").strip()
        severity_level = request.form.get("severity_level", "Moderate").strip()
        is_healthy = bool(request.form.get("is_healthy"))
        description = request.form.get("description", "").strip()
        causes = request.form.get("causes", "").strip()
        prevention = request.form.get("prevention", "").strip()
        agricultural_practices = request.form.get("agricultural_practices", "").strip()
        expert_advice = request.form.get("expert_consultation_advice", "").strip()
        symptom_text = request.form.get("symptom_text", "").strip()
        treatment_text = request.form.get("treatment_text", "").strip()

        if not plant_id or not class_label or not name or not description:
            flash("Plant, class label, disease name, and description are required.", "danger")
        elif Disease.query.filter_by(class_label=class_label).first():
            flash(f"Class label '{class_label}' already exists.", "warning")
        else:
            d = Disease(
                plant_id=plant_id,
                class_label=class_label[:160],
                name=name[:150],
                scientific_name=scientific_name[:160] or None,
                disease_category=disease_category[:80],
                is_healthy=is_healthy,
                severity_level=severity_level[:40],
                description=description,
                causes=causes or "Environmental or pathogen factors.",
                prevention=prevention or "Practice crop rotation and field sanitation.",
                agricultural_practices=agricultural_practices or "Regular scouting and balanced irrigation.",
                expert_consultation_advice=expert_advice or "Consult local agricultural extension services.",
            )
            db.session.add(d)
            db.session.flush()
            if symptom_text:
                db.session.add(
                    DiseaseSymptom(
                        disease_id=d.id,
                        symptom_title="Primary Visual Symptom",
                        symptom_detail=symptom_text,
                        affected_part="Leaf",
                        sort_order=1,
                    )
                )
            if treatment_text:
                db.session.add(
                    DiseaseTreatment(
                        disease_id=d.id,
                        treatment_type="Cultural",
                        title="Recommended Management",
                        description=treatment_text,
                        precaution_note="Follow local agricultural extension and product label guidance.",
                        sort_order=1,
                    )
                )
            db.session.commit()
            log_event(
                action="ADMIN_ADD_DISEASE",
                entity_type="disease",
                entity_id=d.id,
                details=f"Added disease profile {d.class_label}",
            )
            flash(f"Disease '{d.name}' added to knowledge base.", "success")
        return redirect(url_for("admin.manage_diseases"))

    plants = Plant.query.order_by(Plant.name.asc()).all()
    diseases = Disease.query.join(Plant).order_by(Plant.name.asc(), Disease.name.asc()).all()
    return render_template("admin/diseases.html", plants=plants, diseases=diseases)


@admin_bp.route("/diseases/<int:disease_id>/edit", methods=["GET", "POST"])
@admin_required
def edit_disease(disease_id: int):
    """Edit an existing disease knowledge base record."""
    disease = db.get_or_404(Disease, disease_id)
    plants = Plant.query.order_by(Plant.name.asc()).all()

    if request.method == "POST":
        disease.plant_id = request.form.get("plant_id", type=int) or disease.plant_id
        disease.name = request.form.get("name", disease.name).strip()[:150]
        disease.scientific_name = request.form.get("scientific_name", "").strip()[:160] or None
        disease.disease_category = request.form.get(
            "disease_category", disease.disease_category
        ).strip()[:80]
        disease.severity_level = request.form.get(
            "severity_level", disease.severity_level
        ).strip()[:40]
        disease.is_healthy = bool(request.form.get("is_healthy"))
        disease.description = request.form.get("description", disease.description).strip()
        disease.causes = request.form.get("causes", disease.causes).strip()
        disease.prevention = request.form.get("prevention", disease.prevention).strip()
        disease.agricultural_practices = request.form.get(
            "agricultural_practices", disease.agricultural_practices
        ).strip()
        disease.expert_consultation_advice = request.form.get(
            "expert_consultation_advice", disease.expert_consultation_advice
        ).strip()
        db.session.commit()

        log_event(
            action="ADMIN_EDIT_DISEASE",
            entity_type="disease",
            entity_id=disease.id,
            details=f"Updated disease {disease.class_label}",
        )
        flash(f"Updated '{disease.name}' successfully.", "success")
        return redirect(url_for("admin.manage_diseases"))

    return render_template("admin/edit_disease.html", disease=disease, plants=plants)


@admin_bp.route("/diseases/<int:disease_id>/delete", methods=["POST"])
@admin_required
def delete_disease(disease_id: int):
    """Remove a disease entry from the knowledge base."""
    disease = db.get_or_404(Disease, disease_id)
    name = disease.name
    db.session.delete(disease)
    db.session.commit()
    log_event(
        action="ADMIN_DELETE_DISEASE",
        entity_type="disease",
        entity_id=disease_id,
        details=f"Deleted disease profile: {name}",
        status="WARNING",
    )
    flash(f"Deleted disease '{name}'.", "success")
    return redirect(url_for("admin.manage_diseases"))


@admin_bp.route("/detections")
@admin_required
def view_detections():
    """View all detection records across the platform."""
    page = max(1, request.args.get("page", 1, type=int))
    pagination = DetectionHistory.query.order_by(
        DetectionHistory.detected_at.desc()
    ).paginate(page=page, per_page=15, error_out=False)
    return render_template(
        "admin/detections.html",
        detections=pagination.items,
        pagination=pagination,
    )


@admin_bp.route("/logs")
@admin_required
def view_logs():
    """View recent system audit logs."""
    page = max(1, request.args.get("page", 1, type=int))
    pagination = SystemLog.query.order_by(SystemLog.created_at.desc()).paginate(
        page=page, per_page=25, error_out=False
    )
    return render_template(
        "admin/logs.html",
        logs=pagination.items,
        pagination=pagination,
    )
