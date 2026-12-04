"""Security helpers, role-based access decorators, and audit logging."""

import re
from functools import wraps
from urllib.parse import urlparse, urljoin
from flask import abort, flash, redirect, request, url_for
from flask_login import current_user
from models import db
from models.detection import SystemLog


def admin_required(view_func):
    """Restrict access exclusively to authenticated administrator accounts."""

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated:
            flash("Please sign in with an administrator account to continue.", "warning")
            return redirect(url_for("auth.login", next=request.url))
        if not current_user.is_admin:
            log_event(
                action="UNAUTHORIZED_ADMIN_ACCESS",
                entity_type="route",
                details=f"Non-admin user attempted to access {request.path}",
                status="WARNING",
            )
            abort(403)
        return view_func(*args, **kwargs)

    return wrapped


def is_safe_redirect_url(target: str) -> bool:
    """Validate that redirect target stays within the same host."""
    if not target:
        return False
    ref_url = urlparse(request.host_url)
    test_url = urlparse(urljoin(request.host_url, target))
    return test_url.scheme in ("http", "https") and ref_url.netloc == test_url.netloc


def validate_password_strength(password: str) -> tuple[bool, str]:
    """Ensure password satisfies minimum security policy."""
    if not password or len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        return False, "Password must contain at least one letter and one number."
    return True, ""


def log_event(
    action: str,
    entity_type: str | None = None,
    entity_id: int | None = None,
    details: str | None = None,
    status: str = "INFO",
    user_id: int | None = None,
) -> None:
    """Write an audit record to system_logs safely without crashing caller flow."""
    try:
        uid = user_id
        if uid is None and current_user and current_user.is_authenticated:
            uid = current_user.id
        ip_addr = request.headers.get("X-Forwarded-For", request.remote_addr)
        if ip_addr and "," in ip_addr:
            ip_addr = ip_addr.split(",")[0].strip()

        entry = SystemLog(
            user_id=uid,
            action=action[:80],
            entity_type=entity_type[:60] if entity_type else None,
            entity_id=entity_id,
            details=details,
            ip_address=ip_addr[:64] if ip_addr else None,
            status=status[:20],
        )
        db.session.add(entry)
        db.session.commit()
    except Exception:
        db.session.rollback()
