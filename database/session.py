"""Database session and engine factory."""

import os
from pathlib import Path

import yaml
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base


def _load_config() -> dict:
    config_path = Path(__file__).parent.parent / "configs" / "database.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def _get_db_url() -> str:
    config = _load_config()

    # Check if running in Docker (use docker config)
    if os.environ.get("DOCKER_ENV") or os.path.exists("/.dockerenv"):
        section = config.get("docker", config["database"])
    else:
        section = config["database"]

    host = os.environ.get("DB_HOST", section["host"])
    port = os.environ.get("DB_PORT", section["port"])
    name = os.environ.get("DB_NAME", section["name"])
    user = os.environ.get("DB_USER", section["user"])
    password = os.environ.get("MEDIA_INTEL_DB_PASSWORD", section["password"])

    return f"postgresql://{user}:{password}@{host}:{port}/{name}"


def create_engine_and_session():
    url = _get_db_url()
    engine = create_engine(
        url,
        pool_size=10,
        max_overflow=20,
        pool_pre_ping=True,
        echo=False,
    )
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    return engine, SessionLocal


def init_db(engine) -> None:
    """Create all tables. Requires pgvector extension to be installed first."""
    Base.metadata.create_all(bind=engine)
