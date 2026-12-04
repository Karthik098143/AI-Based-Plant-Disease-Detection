"""Flask Application Factory & Entrypoint for AI-Based Plant Disease Detection System."""

import os
from flask import Flask, render_template
from flask_login import LoginManager
from flask_wtf.csrf import CSRFProtect

from config import Config
from models import db
from models.user import User

csrf = CSRFProtect()
login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.login_message = "Please sign in to access this page."
login_manager.login_message_category = "info"


@login_manager.user_loader
def load_user(user_id: str):
    """Load authenticated user by ID for Flask-Login."""
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None


def create_app(config_class=Config) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config.from_object(config_class)

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["REPORT_FOLDER"], exist_ok=True)
    os.makedirs(app.config["MODEL_DIR"], exist_ok=True)

    db.init_app(app)
    csrf.init_app(app)
    login_manager.init_app(app)

    from routes.auth import auth_bp
    from routes.dashboard import dashboard_bp
    from routes.detection import detection_bp
    from routes.history import history_bp
    from routes.diseases import diseases_bp
    from routes.admin import admin_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(detection_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(diseases_bp)
    app.register_blueprint(admin_bp)

    @app.context_processor
    def inject_globals():
        """Expose global config flags cleanly to Jinja templates."""
        return {
            "app_name": app.config.get("APP_NAME", "AgroVision AI"),
            "demo_mode": bool(app.config.get("DEMO_MODE", False)),
            "max_upload_mb": app.config.get("MAX_UPLOAD_MB", 5),
        }

    @app.errorhandler(403)
    def forbidden(_err):
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def not_found(_err):
        return render_template("errors/404.html"), 404

    @app.errorhandler(413)
    def payload_too_large(_err):
        return render_template("errors/413.html"), 413

    return app


app = create_app()

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        from database.seed_data import seed_database

        seed_database()
    app.run(host="127.0.0.1", port=5000, debug=bool(app.config.get("DEBUG", False)))
