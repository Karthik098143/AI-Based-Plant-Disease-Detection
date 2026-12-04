"""UploadedImage, DetectionHistory, Feedback, and SystemLog models."""

import json
from models import db
from models.user import utcnow


class UploadedImage(db.Model):
    """Metadata for securely stored user-uploaded leaf images."""

    __tablename__ = "uploaded_images"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    original_filename = db.Column(db.String(255), nullable=False)
    stored_filename = db.Column(db.String(255), unique=True, nullable=False)
    file_path = db.Column(db.String(500), nullable=False)
    mime_type = db.Column(db.String(80), nullable=False)
    file_size_bytes = db.Column(db.Integer, nullable=False)
    width = db.Column(db.Integer, nullable=True)
    height = db.Column(db.Integer, nullable=True)
    sha256_hash = db.Column(db.String(64), nullable=True)
    uploaded_at = db.Column(db.DateTime, default=utcnow, nullable=False, index=True)

    user = db.relationship("User", back_populates="uploaded_images")
    detections = db.relationship(
        "DetectionHistory", back_populates="uploaded_image", cascade="all, delete-orphan"
    )


class DetectionHistory(db.Model):
    """Persistent record of AI plant disease inference results."""

    __tablename__ = "detection_history"

    id = db.Column(db.Integer, primary_key=True)
    detection_code = db.Column(db.String(40), unique=True, nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    uploaded_image_id = db.Column(
        db.Integer, db.ForeignKey("uploaded_images.id"), nullable=False
    )
    plant_id = db.Column(db.Integer, db.ForeignKey("plants.id"), nullable=True, index=True)
    disease_id = db.Column(db.Integer, db.ForeignKey("diseases.id"), nullable=True, index=True)
    predicted_class_label = db.Column(db.String(160), nullable=False)
    predicted_plant_name = db.Column(db.String(100), nullable=False)
    predicted_disease_name = db.Column(db.String(150), nullable=False)
    confidence_score = db.Column(db.Float, nullable=False)
    health_status = db.Column(db.String(40), nullable=False, index=True)
    is_low_confidence = db.Column(db.Boolean, default=False, nullable=False)
    is_unsupported = db.Column(db.Boolean, default=False, nullable=False)
    is_demo_prediction = db.Column(db.Boolean, default=False, nullable=False)
    top_predictions_json = db.Column(db.Text, nullable=True)
    inference_time_ms = db.Column(db.Integer, nullable=True)
    notes = db.Column(db.Text, nullable=True)
    detected_at = db.Column(db.DateTime, default=utcnow, nullable=False, index=True)

    user = db.relationship("User", back_populates="detections")
    uploaded_image = db.relationship("UploadedImage", back_populates="detections")
    plant = db.relationship("Plant", back_populates="detections")
    disease = db.relationship("Disease", back_populates="detections")
    feedbacks = db.relationship(
        "Feedback", back_populates="detection", cascade="all, delete-orphan", lazy="dynamic"
    )

    @property
    def confidence_percent(self) -> float:
        """Return confidence formatted as percentage 0-100."""
        return round(float(self.confidence_score or 0.0) * 100.0, 2)

    @property
    def top_predictions(self) -> list:
        """Deserialize top predictions JSON safely."""
        if not self.top_predictions_json:
            return []
        try:
            return json.loads(self.top_predictions_json)
        except (ValueError, TypeError):
            return []


class Feedback(db.Model):
    """User feedback on prediction accuracy and usefulness."""

    __tablename__ = "feedback"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    detection_id = db.Column(
        db.Integer, db.ForeignKey("detection_history.id"), nullable=False, index=True
    )
    rating = db.Column(db.Integer, nullable=False)
    is_accurate = db.Column(db.Boolean, nullable=True)
    comments = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    user = db.relationship("User", back_populates="feedbacks")
    detection = db.relationship("DetectionHistory", back_populates="feedbacks")


class SystemLog(db.Model):
    """Audit trail for authentication, detection, reports, and admin actions."""

    __tablename__ = "system_logs"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)
    action = db.Column(db.String(80), nullable=False, index=True)
    entity_type = db.Column(db.String(60), nullable=True)
    entity_id = db.Column(db.Integer, nullable=True)
    details = db.Column(db.Text, nullable=True)
    ip_address = db.Column(db.String(64), nullable=True)
    status = db.Column(db.String(20), nullable=False, default="INFO")
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False, index=True)

    user = db.relationship("User", back_populates="logs")
