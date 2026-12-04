"""Plant, Disease, DiseaseSymptom, and DiseaseTreatment SQLAlchemy models."""

from models import db
from models.user import utcnow


class Plant(db.Model):
    """Supported crop/plant species."""

    __tablename__ = "plants"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), unique=True, nullable=False, index=True)
    scientific_name = db.Column(db.String(150), nullable=True)
    category = db.Column(db.String(60), nullable=False, default="Crop")
    description = db.Column(db.Text, nullable=False)
    image_filename = db.Column(db.String(255), nullable=True)
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow, nullable=False)

    diseases = db.relationship(
        "Disease", back_populates="plant", cascade="all, delete-orphan", lazy="dynamic"
    )
    detections = db.relationship("DetectionHistory", back_populates="plant", lazy="dynamic")

    def __repr__(self) -> str:
        return f"<Plant {self.name}>"


class Disease(db.Model):
    """Plant disease knowledge base entry mapped to ML class label."""

    __tablename__ = "diseases"

    id = db.Column(db.Integer, primary_key=True)
    plant_id = db.Column(db.Integer, db.ForeignKey("plants.id"), nullable=False, index=True)
    class_label = db.Column(db.String(160), unique=True, nullable=False, index=True)
    name = db.Column(db.String(150), nullable=False)
    scientific_name = db.Column(db.String(160), nullable=True)
    disease_category = db.Column(db.String(80), nullable=False, index=True)
    is_healthy = db.Column(db.Boolean, default=False, nullable=False)
    severity_level = db.Column(db.String(40), nullable=False, default="Moderate")
    description = db.Column(db.Text, nullable=False)
    causes = db.Column(db.Text, nullable=False)
    prevention = db.Column(db.Text, nullable=False)
    agricultural_practices = db.Column(db.Text, nullable=False)
    expert_consultation_advice = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow, nullable=False)

    plant = db.relationship("Plant", back_populates="diseases")
    symptoms = db.relationship(
        "DiseaseSymptom",
        back_populates="disease",
        cascade="all, delete-orphan",
        order_by="DiseaseSymptom.sort_order",
    )
    treatments = db.relationship(
        "DiseaseTreatment",
        back_populates="disease",
        cascade="all, delete-orphan",
        order_by="DiseaseTreatment.sort_order",
    )
    detections = db.relationship("DetectionHistory", back_populates="disease", lazy="dynamic")

    def __repr__(self) -> str:
        return f"<Disease {self.class_label}>"


class DiseaseSymptom(db.Model):
    """Normalized symptoms associated with a plant disease."""

    __tablename__ = "disease_symptoms"

    id = db.Column(db.Integer, primary_key=True)
    disease_id = db.Column(db.Integer, db.ForeignKey("diseases.id"), nullable=False, index=True)
    symptom_title = db.Column(db.String(150), nullable=False)
    symptom_detail = db.Column(db.Text, nullable=False)
    affected_part = db.Column(db.String(60), nullable=False, default="Leaf")
    sort_order = db.Column(db.Integer, nullable=False, default=1)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    disease = db.relationship("Disease", back_populates="symptoms")


class DiseaseTreatment(db.Model):
    """Normalized treatment and management strategies for a disease."""

    __tablename__ = "disease_treatments"

    id = db.Column(db.Integer, primary_key=True)
    disease_id = db.Column(db.Integer, db.ForeignKey("diseases.id"), nullable=False, index=True)
    treatment_type = db.Column(db.String(60), nullable=False, default="Cultural")
    title = db.Column(db.String(150), nullable=False)
    description = db.Column(db.Text, nullable=False)
    precaution_note = db.Column(db.Text, nullable=True)
    sort_order = db.Column(db.Integer, nullable=False, default=1)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    disease = db.relationship("Disease", back_populates="treatments")
