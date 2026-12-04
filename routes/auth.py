"""Authentication, registration, logout, and profile management routes."""

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from models import db
from models.user import Role, User, utcnow
from utils.security import is_safe_redirect_url, log_event, validate_password_strength

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """Register a new standard user account."""
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.user_dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        phone = request.form.get("phone", "").strip()
        location = request.form.get("location", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if len(full_name) < 2:
            flash("Please enter your full name (at least 2 characters).", "danger")
            return render_template("register.html", form=request.form)

        if "@" not in email or "." not in email.split("@")[-1]:
            flash("Please enter a valid email address.", "danger")
            return render_template("register.html", form=request.form)

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("register.html", form=request.form)

        ok, msg = validate_password_strength(password)
        if not ok:
            flash(msg, "danger")
            return render_template("register.html", form=request.form)

        if User.query.filter_by(email=email).first():
            flash("An account with this email address already exists.", "warning")
            return render_template("register.html", form=request.form)

        user_role = Role.query.filter_by(name="user").first()
        if not user_role:
            user_role = Role(name="user", description="Standard user role")
            db.session.add(user_role)
            db.session.flush()

        user = User(
            role_id=user_role.id,
            full_name=full_name[:120],
            email=email[:160],
            phone=phone[:30] or None,
            location=location[:120] or None,
            is_active=True,
        )
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        log_event(
            action="USER_REGISTER",
            entity_type="user",
            entity_id=user.id,
            details=f"Registered new user {user.email}",
            user_id=user.id,
        )
        flash("Registration successful! Please sign in with your credentials.", "success")
        return redirect(url_for("auth.login"))

    return render_template("register.html", form={})


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate user or administrator and establish session."""
    if current_user.is_authenticated:
        return redirect(
            url_for("admin.admin_dashboard")
            if current_user.is_admin
            else url_for("dashboard.user_dashboard")
        )

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        remember = bool(request.form.get("remember"))

        user = User.query.filter_by(email=email).first()
        if not user or not user.check_password(password):
            log_event(
                action="LOGIN_FAILED",
                entity_type="user",
                details=f"Failed login attempt for email: {email}",
                status="WARNING",
            )
            flash("Invalid email or password.", "danger")
            return render_template("login.html", email=email)

        if not user.is_active:
            log_event(
                action="LOGIN_BLOCKED_INACTIVE",
                entity_type="user",
                entity_id=user.id,
                details=f"Inactive account attempted login: {user.email}",
                status="WARNING",
                user_id=user.id,
            )
            flash("Your account has been deactivated. Contact an administrator.", "danger")
            return render_template("login.html", email=email)

        login_user(user, remember=remember)
        user.last_login_at = utcnow()
        db.session.commit()

        log_event(
            action="USER_LOGIN",
            entity_type="user",
            entity_id=user.id,
            details=f"User {user.email} signed in ({user.role_name})",
            user_id=user.id,
        )

        next_url = request.args.get("next") or request.form.get("next")
        if next_url and is_safe_redirect_url(next_url):
            return redirect(next_url)
        if user.is_admin:
            return redirect(url_for("admin.admin_dashboard"))
        return redirect(url_for("dashboard.user_dashboard"))

    return render_template("login.html", email="")


@auth_bp.route("/logout", methods=["POST", "GET"])
@login_required
def logout():
    """Log out current user securely."""
    uid = current_user.id
    email = current_user.email
    logout_user()
    log_event(
        action="USER_LOGOUT",
        entity_type="user",
        entity_id=uid,
        details=f"User {email} signed out",
        user_id=uid,
    )
    flash("You have been signed out safely.", "info")
    return redirect(url_for("dashboard.index"))


@auth_bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    """Allow authenticated user to update profile details or password."""
    if request.method == "POST":
        action = request.form.get("form_action", "update_profile")
        if action == "update_profile":
            full_name = request.form.get("full_name", "").strip()
            phone = request.form.get("phone", "").strip()
            location = request.form.get("location", "").strip()
            if len(full_name) < 2:
                flash("Full name must be at least 2 characters.", "danger")
            else:
                current_user.full_name = full_name[:120]
                current_user.phone = phone[:30] or None
                current_user.location = location[:120] or None
                db.session.commit()
                log_event(
                    action="PROFILE_UPDATED",
                    entity_type="user",
                    entity_id=current_user.id,
                    details="User updated profile metadata.",
                )
                flash("Profile details updated.", "success")

        elif action == "change_password":
            current_pw = request.form.get("current_password", "")
            new_pw = request.form.get("new_password", "")
            confirm_pw = request.form.get("confirm_password", "")

            if not current_user.check_password(current_pw):
                flash("Current password is incorrect.", "danger")
            elif new_pw != confirm_pw:
                flash("New passwords do not match.", "danger")
            else:
                ok, msg = validate_password_strength(new_pw)
                if not ok:
                    flash(msg, "danger")
                else:
                    current_user.set_password(new_pw)
                    db.session.commit()
                    log_event(
                        action="PASSWORD_CHANGED",
                        entity_type="user",
                        entity_id=current_user.id,
                        details="User changed account password.",
                    )
                    flash("Password changed successfully.", "success")

        return redirect(url_for("auth.profile"))

    return render_template("profile.html")
