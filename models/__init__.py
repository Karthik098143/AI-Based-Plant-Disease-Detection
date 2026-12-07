"""SQLAlchemy extensions and model exports."""

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

from models.user import Role, User  # noqa: E402, F401
from models.disease import Plant, Disease, DiseaseSymptom, DiseaseTreatment  # noqa: E402, F401
from models.detection import UploadedImage, DetectionHistory, Feedback, SystemLog  # noqa: E402, F401

__all__ = [
    "db",
    "Role",
    "User",
    "Plant",
    "Disease",
    "DiseaseSymptom",
    "DiseaseTreatment",
    "UploadedImage",
    "DetectionHistory",
    "Feedback",
    "SystemLog",
]
