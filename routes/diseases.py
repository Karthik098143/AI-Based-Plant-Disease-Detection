"""Public searchable plant & disease knowledge library routes."""

from flask import Blueprint, jsonify, render_template, request
from models import db
from models.disease import Disease, Plant

diseases_bp = Blueprint("diseases", __name__)


@diseases_bp.route("/diseases")
def library():
    """Searchable and filterable plant disease knowledge library."""
    plant_id = request.args.get("plant_id", type=int)
    crop_category = request.args.get("crop_category", "").strip()
    category = request.args.get("category", "").strip()
    health = request.args.get("health", "").strip()
    query_text = request.args.get("q", "").strip()

    q = Disease.query.join(Plant)
    if plant_id:
        q = q.filter(Disease.plant_id == plant_id)
    if crop_category:
        q = q.filter(Plant.category == crop_category)
    if category:
        q = q.filter(Disease.disease_category == category)
    if health == "healthy":
        q = q.filter(Disease.is_healthy.is_(True))
    elif health == "diseased":
        q = q.filter(Disease.is_healthy.is_(False))
    if query_text:
        like_pat = f"%{query_text}%"
        q = q.filter(
            (Disease.name.ilike(like_pat))
            | (Disease.scientific_name.ilike(like_pat))
            | (Disease.description.ilike(like_pat))
            | (Plant.name.ilike(like_pat))
            | (Plant.category.ilike(like_pat))
        )

    diseases = q.order_by(Plant.name.asc(), Disease.is_healthy.asc(), Disease.name.asc()).all()
    plants = Plant.query.filter_by(is_active=True).order_by(Plant.name.asc()).all()
    crop_categories = sorted(
        {p.category for p in plants if p.category}
    )
    categories = [
        row[0]
        for row in Disease.query.with_entities(Disease.disease_category).distinct().all()
    ]

    return render_template(
        "diseases.html",
        diseases=diseases,
        plants=plants,
        crop_categories=crop_categories,
        categories=sorted(categories),
        selected_plant_id=plant_id,
        selected_crop_category=crop_category,
        selected_category=category,
        selected_health=health,
        query_text=query_text,
    )


@diseases_bp.route("/diseases/<int:disease_id>")
def disease_detail(disease_id: int):
    """Detailed agronomic profile for a specific plant disease."""
    disease = db.get_or_404(Disease, disease_id)
    related = (
        Disease.query.filter(
            Disease.plant_id == disease.plant_id, Disease.id != disease.id
        )
        .order_by(Disease.name.asc())
        .limit(4)
        .all()
    )
    return render_template("disease_detail.html", disease=disease, related=related)


@diseases_bp.route("/api/diseases")
def api_diseases():
    """REST JSON endpoint returning filtered diseases."""
    q_text = request.args.get("q", "").strip()
    plant_name = request.args.get("plant", "").strip()

    q = Disease.query.join(Plant)
    if plant_name:
        q = q.filter(Plant.name.ilike(plant_name))
    if q_text:
        like_pat = f"%{q_text}%"
        q = q.filter((Disease.name.ilike(like_pat)) | (Disease.description.ilike(like_pat)))

    items = [
        {
            "id": d.id,
            "plant": d.plant.name,
            "name": d.name,
            "class_label": d.class_label,
            "scientific_name": d.scientific_name,
            "category": d.disease_category,
            "is_healthy": d.is_healthy,
            "severity_level": d.severity_level,
        }
        for d in q.order_by(Plant.name.asc(), Disease.name.asc()).all()
    ]
    return jsonify({"count": len(items), "diseases": items})
