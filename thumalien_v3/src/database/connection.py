"""src/database/connection.py — Connexion SQLAlchemy avec pool optimisé."""
import logging
from contextlib import contextmanager
from functools import lru_cache
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from config import get_settings
from src.database.models import Base

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_engine():
    settings = get_settings()
    engine = create_engine(settings.database_url, pool_size=5, max_overflow=10,
                           pool_pre_ping=True, pool_recycle=3600, echo=False)
    return engine


@lru_cache(maxsize=1)
def get_session_factory():
    return sessionmaker(bind=get_engine(), autocommit=False, autoflush=False)


@contextmanager
def get_session() -> Session:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    Base.metadata.create_all(get_engine())
    logger.info("Base de données initialisée.")


def test_connection() -> bool:
    try:
        with get_engine().connect() as conn:
            version = conn.execute(text("SELECT version()")).scalar()
        print(f"✅ PostgreSQL connecté : {version}")
        return True
    except Exception as e:
        print(f"❌ Connexion DB échouée : {e}")
        return False
