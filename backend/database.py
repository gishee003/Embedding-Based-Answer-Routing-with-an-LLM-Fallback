from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv
import os

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:password@localhost:5432/adaptive_viva"
)

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Dependency for FastAPI routes."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def run_lightweight_migrations():
    """
    Phase B (see tree_writer.py) added a new table and a new column. This
    project has no migration framework (Alembic etc.) — `Base.metadata.create_all()`
    in seed.py only creates tables that don't exist yet, it never alters an
    existing table, so a database seeded before Phase B needs this to pick up
    the new column without a destructive re-seed. Safe to run on every startup:
    both statements are no-ops once already applied.
    """
    with engine.connect() as conn:
        conn.execute(text(
            "ALTER TABLE answer_clusters ADD COLUMN IF NOT EXISTS category TEXT;"
        ))
        conn.commit()
    # The new cluster_phrasings table itself is created by Base.metadata.create_all()
    # in models.py's import chain — create_all() DOES create missing tables, it just
    # can't alter existing ones, which is what the ALTER TABLE above is for.
