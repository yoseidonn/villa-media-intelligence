"""Database session dependency for FastAPI."""

from database.session import create_engine_and_session

engine, SessionLocal = create_engine_and_session()


def get_db():
    """Yield a database session, ensuring cleanup."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
