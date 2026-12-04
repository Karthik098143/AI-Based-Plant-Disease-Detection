"""User and Role SQLAlchemy models with authentication helpers."""

from datetime import datetime, timezone
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from models import db


def utcnow() -> datetime:
    """Return naive UTC datetime compatible with MySQL DATETIME columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Role(db.Model):
    """Access control roles (admin, user, guest)."""

    __tablename__ = "roles"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(50), unique=True, nullable=False)
    description = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    users = db.relationship("User", back_populates="role", lazy="dynamic")

    def __repr__(self) -> str:
        return f"<Role {self.name}>"


class User(UserMixin, db.Model):
    """Registered users and administrators."""

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    role_id = db.Column(db.Integer, db.ForeignKey("roles.id"), nullable=False, index=True)
    full_name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(160), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    phone = db.Column(db.String(30), nullable=True)
    location = db.Column(db.String(120), nullable=True)
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow, nullable=False)
    last_login_at = db.Column(db.DateTime, nullable=True)

    role = db.relationship("Role", back_populates="users")
    uploaded_images = db.relationship(
        "UploadedImage", back_populates="user", cascade="all, delete-orphan", lazy="dynamic"
    )
    detections = db.relationship(
        "DetectionHistory", back_populates="user", cascade="all, delete-orphan", lazy="dynamic"
    )
    feedbacks = db.relationship(
        "Feedback", back_populates="user", cascade="all, delete-orphan", lazy="dynamic"
    )
    logs = db.relationship("SystemLog", back_populates="user", lazy="dynamic")

    def set_password(self, raw_password: str) -> None:
        """Hash and store password securely using pbkdf2:sha256."""
        self.password_hash = generate_password_hash(
            raw_password, method="pbkdf2:sha256", salt_length=16
        )

    def check_password(self, raw_password: str) -> bool:
        """Verify plaintext password against stored hash."""
        return check_password_hash(self.password_hash, raw_password)

    @property
    def is_admin(self) -> bool:
        """Return True if user holds the admin role."""
        return bool(self.role and self.role.name == "admin")

    @property
    def role_name(self) -> str:
        """Return lowercase role name."""
        return self.role.name if self.role else "guest"

    def get_id(self) -> str:
        """Flask-Login user identifier."""
        return str(self.id)

    def __repr__(self) -> str:
        return f"<User {self.email} ({self.role_name})>"
