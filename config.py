"""Application configuration for AI-Based Plant Disease Detection System."""

import os
from datetime import timedelta
from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))


def _build_database_uri() -> str:
    """Build SQLAlchemy database URI from environment variables."""
    explicit_uri = os.getenv("DATABASE_URL")
    if explicit_uri:
        return explicit_uri

    host = os.getenv("DB_HOST", "127.0.0.1")
    port = os.getenv("DB_PORT", "3306")
    name = os.getenv("DB_NAME", "plant_disease_detection")
    user = os.getenv("DB_USER", "root")
    password = os.getenv("DB_PASSWORD", "")
    if password:
        return f"mysql+pymysql://{user}:{password}@{host}:{port}/{name}?charset=utf8mb4"
    return f"mysql+pymysql://{user}@{host}:{port}/{name}?charset=utf8mb4"


class Config:
    """Base configuration shared across environments."""

    APP_NAME = "AgroVision AI — Plant Disease Detection System"
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-change-me-in-production-39a8c1f2")

    SQLALCHEMY_DATABASE_URI = _build_database_uri()
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {
        "pool_pre_ping": True,
        "pool_recycle": 280,
    }

    # Session & Cookie Security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    PERMANENT_SESSION_LIFETIME = timedelta(hours=8)
    WTF_CSRF_TIME_LIMIT = 3600

    # File Upload & Report Storage
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    REPORT_FOLDER = os.path.join(BASE_DIR, "reports")
    MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "5"))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

    # ML Model Paths & Decision Thresholds
    ML_DIR = os.path.join(BASE_DIR, "ml")
    MODEL_DIR = os.path.join(ML_DIR, "model")
    MODEL_PATH = os.path.join(MODEL_DIR, "plant_disease_mobilenetv2.keras")
    CLASS_INDEX_PATH = os.path.join(MODEL_DIR, "class_indices.json")
    ONNX_MODEL_PATH = os.path.join(MODEL_DIR, "plant_disease_mobilenetv2.onnx")
    ONNX_CONFIG_PATH = os.path.join(MODEL_DIR, "onnx_config.json")
    CROPGUARD_ONNX_PATH = os.path.join(MODEL_DIR, "cropguard_resnet50.onnx")
    CROPGUARD_CLASSES_PATH = os.path.join(MODEL_DIR, "cropguard_classes.json")
    BANANA_ONNX_PATH = os.path.join(MODEL_DIR, "banana_classifier.onnx")
    BANANA_CLASSES_PATH = os.path.join(MODEL_DIR, "banana_classes.json")
    METRICS_PATH = os.path.join(MODEL_DIR, "evaluation_metrics.json")

    IMAGE_SIZE = (224, 224)
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))
    UNSUPPORTED_THRESHOLD = float(os.getenv("UNSUPPORTED_THRESHOLD", "0.35"))
    DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() == "true"


class TestingConfig(Config):
    """Configuration for automated test suite."""

    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "TEST_DATABASE_URL",
        "sqlite:///:memory:",
    )
    SQLALCHEMY_ENGINE_OPTIONS = {}
