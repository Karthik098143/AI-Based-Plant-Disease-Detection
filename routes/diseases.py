"""Public searchable plant & disease knowledge library and real-time Q&A routes."""

from flask import Blueprint, jsonify, render_template, request
from models.disease import Disease, Plant
from utils.live_research import answer_plant_question
from utils.prevention_engine import CATEGORY_PREVENTION_PLAYBOOKS, build_prevention_plan
from utils.security import log_event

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

    # Automatic real-time lookup fallback when local DB returns 0 results for a query
    live_answer = None
    if query_text and not diseases:
        live_answer = answer_plant_question(query_text, force_web=True)
        log_event(
            action="LIVE_LIBRARY_FALLBACK",
            entity_type="query",
            details=f"Query '{query_text[:120]}' had 0 exact local matches; fetched {len(live_answer.web_sources)} live web sources.",
        )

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
        live_answer=live_answer,
    )


@diseases_bp.route("/diseases/<int:disease_id>")
def disease_detail(disease_id: int):
    """Detailed agronomic profile for a specific plant disease."""
    from models import db

    disease = db.get_or_404(Disease, disease_id)
    related = (
        Disease.query.filter(
            Disease.plant_id == disease.plant_id, Disease.id != disease.id
        )
        .order_by(Disease.name.asc())
        .limit(4)
        .all()
    )
    prevention_plan = build_prevention_plan(disease=disease)
    return render_template(
        "disease_detail.html",
        disease=disease,
        related=related,
        prevention_plan=prevention_plan,
    )


@diseases_bp.route("/prevention")
def prevention_hub():
    """Interactive crop & pathogen disease prevention planner."""
    selected_crop_id = request.args.get("plant_id", type=int)
    selected_cat = request.args.get("category", "Fungal").strip()
    if selected_cat not in CATEGORY_PREVENTION_PLAYBOOKS:
        selected_cat = "Fungal"

    plants = Plant.query.filter_by(is_active=True).order_by(Plant.name.asc()).all()
    selected_plant = None
    crop_diseases = []
    if selected_crop_id:
        from models import db

        selected_plant = db.session.get(Plant, selected_crop_id)
        if selected_plant:
            crop_diseases = (
                Disease.query.filter_by(plant_id=selected_plant.id)
                .order_by(Disease.is_healthy.asc(), Disease.name.asc())
                .all()
            )
            if not request.args.get("category") and crop_diseases:
                first_diseased = next((d for d in crop_diseases if not d.is_healthy), crop_diseases[0])
                selected_cat = first_diseased.disease_category

    plan = build_prevention_plan(
        disease=next((d for d in crop_diseases if not d.is_healthy), None) if crop_diseases else None,
        category_override=selected_cat,
    )
    return render_template(
        "prevention.html",
        plants=plants,
        selected_plant=selected_plant,
        crop_diseases=crop_diseases,
        categories=list(CATEGORY_PREVENTION_PLAYBOOKS.keys()),
        selected_cat=selected_cat,
        plan=plan,
    )


@diseases_bp.route("/ask", methods=["GET", "POST"])
def ask_assistant():
    """Interactive Agronomic Q&A combining local MySQL knowledge and real-time web retrieval."""
    question = (
        request.form.get("q")
        if request.method == "POST"
        else request.args.get("q", "")
    )
    question = (question or "").strip()
    force_web = bool(
        request.form.get("include_web") or request.args.get("include_web")
    )

    answer = None
    if question:
        answer = answer_plant_question(question, force_web=force_web)
        log_event(
            action="LIVE_QA_QUERY",
            entity_type="query",
            details=f"Q: '{question[:120]}' | local={len(answer.local_matches)} | web={len(answer.web_sources)}",
        )

    return render_template(
        "ask.html",
        question=question,
        force_web=force_web,
        answer=answer,
    )


@diseases_bp.route("/api/ask", methods=["GET", "POST"])
def api_ask():
    """REST JSON API for real-time plant disease Q&A."""
    data = request.get_json(silent=True) or {}
    question = (
        data.get("q")
        or request.form.get("q")
        or request.args.get("q")
        or ""
    ).strip()
    if not question:
        return jsonify({"ok": False, "error": "Query parameter 'q' is required."}), 400

    force_web = bool(data.get("include_web") or request.args.get("include_web"))
    res = answer_plant_question(question, force_web=force_web)

    return jsonify(
        {
            "ok": True,
            "query": res.query,
            "answered_at": res.answered_at,
            "used_realtime_web": res.used_realtime_web,
            "synthesized_answer": res.synthesized_answer,
            "local_matches": [
                {
                    "id": d.id,
                    "plant": d.plant.name,
                    "name": d.name,
                    "category": d.disease_category,
                    "severity": d.severity_level,
                    "description": d.description,
                }
                for d in res.local_matches
            ],
            "web_sources": [
                {
                    "title": w.title,
                    "summary": w.summary,
                    "url": w.url,
                    "provider": w.provider,
                }
                for w in res.web_sources
            ],
            "error_note": res.error_note,
        }
    )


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
