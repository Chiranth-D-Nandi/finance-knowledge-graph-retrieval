"""SQLAlchemy engine and session management for PostgreSQL + pgvector."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Dict, Iterator, Tuple

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import settings

_SESSION_FACTORIES: Dict[str, Tuple[Engine, sessionmaker[Session]]] = {}


@lru_cache(maxsize=8)
def _cached_engine(url: str) -> Engine:
    kwargs: Dict[str, object] = {"pool_pre_ping": True, "future": True}
    if not url.startswith("sqlite"):
        kwargs.update({"pool_size": 5, "max_overflow": 10})
    return create_engine(url, **kwargs)


def get_engine(database_url: str | None = None) -> Engine:
    """Return a pooled SQLAlchemy Engine cached by database URL."""
    url = database_url or settings.DATABASE_URL
    return _cached_engine(url)


def _get_session_factory(url: str) -> sessionmaker[Session]:
    eng = get_engine(url)
    entry = _SESSION_FACTORIES.get(url)
    if entry is None or entry[0] is not eng:
        factory = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)
        _SESSION_FACTORIES[url] = (eng, factory)
        return factory
    return entry[1]


engine = get_engine()
SessionLocal = _get_session_factory(settings.DATABASE_URL)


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
    """Provide a transactional scope backed by cached connection pools."""
    if database_url is not None and database_url != settings.DATABASE_URL:
        session = _get_session_factory(database_url)()
    else:
        session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
