"""SQLAlchemy engine and session management for PostgreSQL + pgvector."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import settings


def get_engine(database_url: str | None = None):
    url = database_url or settings.DATABASE_URL
    return create_engine(url, pool_pre_ping=True, future=True)


engine = get_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def check_db_connection(database_url: str | None = None) -> bool:
    """Return True if PostgreSQL is reachable and pgvector extension is installed."""
    url = database_url or settings.DATABASE_URL
    eng = create_engine(url, pool_pre_ping=True, future=True, connect_args={"connect_timeout": 2})
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
            res = conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).first()
            return res is not None
    except Exception:
        return False
    finally:
        eng.dispose()


@contextmanager
def session_scope(database_url: str | None = None) -> Iterator[Session]:
    """Provide a transactional scope around a series of operations."""
    if database_url is not None:
        eng = get_engine(database_url)
        factory = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)
        session = factory()
    else:
        eng = None
        session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
        if eng is not None:
            eng.dispose()
