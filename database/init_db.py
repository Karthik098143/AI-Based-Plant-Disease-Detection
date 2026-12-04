"""Database initialization CLI script for creating tables and seeding initial data."""

import os
import sys

# Ensure project root is on sys.path when invoked as `python database/init_db.py`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pymysql  # noqa: E402
from config import Config  # noqa: E402
from flask import Flask  # noqa: E402
from models import db  # noqa: E402
from database.seed_data import seed_database  # noqa: E402


def ensure_mysql_database() -> None:
    """Create the target MySQL database if it does not yet exist."""
    uri = Config.SQLALCHEMY_DATABASE_URI
    if not uri.startswith("mysql+pymysql"):
        return

    host = os.getenv("DB_HOST", "127.0.0.1")
    port = int(os.getenv("DB_PORT", "3306"))
    user = os.getenv("DB_USER", "root")
    password = os.getenv("DB_PASSWORD", "")
    db_name = os.getenv("DB_NAME", "plant_disease_detection")

    conn = pymysql.connect(host=host, port=port, user=user, password=password, charset="utf8mb4")
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
            )
        conn.commit()
    finally:
        conn.close()


def main() -> None:
    """Create schema tables and populate initial seed records."""
    ensure_mysql_database()

    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)

    with app.app_context():
        db.create_all()
        plants_count, diseases_count = seed_database()
        print(
            f"[OK] Database initialized successfully: {plants_count} plants, "
            f"{diseases_count} disease profiles seeded."
        )


if __name__ == "__main__":
    main()
