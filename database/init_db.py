"""Initialize the database: create extension, schema, and tables.

Usage: python -m database.init_db
"""

import sys

import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

from database.session import _get_db_url, init_db, create_engine_and_session


def create_database_and_extension():
    """Create the database if it doesn't exist, then install pgvector."""
    url = _get_db_url()

    # Parse connection details
    import os
    import yaml
    from pathlib import Path

    config_path = Path(__file__).parent.parent / "configs" / "database.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    if os.environ.get("DOCKER_ENV") or os.path.exists("/.dockerenv"):
        section = config.get("docker", config["database"])
    else:
        section = config["database"]

    host = os.environ.get("DB_HOST", section["host"])
    port = os.environ.get("DB_PORT", section["port"])
    name = os.environ.get("DB_NAME", section["name"])
    user = os.environ.get("DB_USER", section["user"])
    password = os.environ.get("MEDIA_INTEL_DB_PASSWORD", section["password"])

    # Connect to default postgres DB to create our DB
    conn = psycopg2.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        dbname="postgres",
    )
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()

    # Create database if not exists
    cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,))
    if not cur.fetchone():
        cur.execute(f'CREATE DATABASE "{name}"')
        print(f"✓ Created database: {name}")
    else:
        print(f"✓ Database already exists: {name}")

    cur.close()
    conn.close()

    # Now connect to our database and create extension
    conn = psycopg2.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        dbname=name,
    )
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    cur = conn.cursor()

    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    print("✓ pgvector extension enabled")

    cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    print("✓ pg_trgm extension enabled")

    cur.close()
    conn.close()


def main():
    print("Initializing Media Intelligence Database...")
    print("-" * 50)

    try:
        create_database_and_extension()
    except Exception as e:
        print(f"✗ Failed to create database/extension: {e}")
        print("  Make sure PostgreSQL is running and pgvector is installed.")
        print("  Install pgvector: https://github.com/pgvector/pgvector#installation")
        sys.exit(1)

    engine, _ = create_engine_and_session()
    init_db(engine)
    print("✓ All tables created")
    print("-" * 50)
    print("Database initialization complete.")


if __name__ == "__main__":
    main()
