"""Database engine and session management.

Supports both SQLite (development) and Postgres (production) with a
simple factory pattern.  By default uses a local SQLite file at
``data/corpus.db``, configurable via the ``MOMO_DATABASE_URL``
environment variable.

Usage::

    from momo.corpus.db.connection import get_session, init_db

    # One-time: create tables
    init_db()

    # Per-operation: open a session
    with get_session() as session:
        session.execute(...)
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

from sqlalchemy import create_engine as _create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from momo.corpus.db.models import Base

# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULT_DATABASE_URL = "sqlite:///data/corpus.db"
"""Default to SQLite at the project root's ``data/`` directory.

This resolves relative to the CWD, which works well for both development
and pip-installed usage when the user runs from the project root.
"""


# ── Engine factory ────────────────────────────────────────────────────────────


def _resolve_url() -> str:
    """Resolve the database URL from the environment or default.

    Priority:
    1. ``MOMO_DATABASE_URL`` env var
    2. ``DATABASE_URL`` env var (common convention)
    3. Default SQLite path
    """
    url = os.environ.get("MOMO_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if url:
        return url

    # For SQLite default, ensure the data/ directory exists
    default_path = Path("data/corpus.db")
    default_path.parent.mkdir(parents=True, exist_ok=True)
    return DEFAULT_DATABASE_URL


_ENGINES: dict[str, Engine] = {}
_SESSION_MAKERS: dict[str, sessionmaker] = {}
_DEFAULT_URL: str | None = None


def create_engine(url: str | None = None, echo: bool = False) -> Engine:
    """Create (or return) the SQLAlchemy engine for the given URL.

    Engines are cached by URL so that in-memory SQLite databases persist
    across calls within the same process.

    Parameters
    ----------
    url:
        Database URL.  Defaults to ``MOMO_DATABASE_URL`` env var or
        ``sqlite:///data/corpus.db``.
    echo:
        Enable SQL echo (for debugging).
    """
    global _ENGINES, _SESSION_MAKERS, _DEFAULT_URL

    resolved = url or _resolve_url()

    if url is None:
        _DEFAULT_URL = resolved

    if resolved in _ENGINES:
        return _ENGINES[resolved]

    connect_args: dict[str, Any] = {}

    # SQLite needs check_same_thread=False for multithreaded access
    if resolved.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    engine = _create_engine(resolved, echo=echo, connect_args=connect_args)
    _ENGINES[resolved] = engine
    _SESSION_MAKERS[resolved] = sessionmaker(bind=engine, expire_on_commit=False)

    return engine


def get_engine(url: str | None = None) -> Engine:
    """Get the engine for the given URL (or default), creating it if necessary."""
    resolved = url or _DEFAULT_URL or _resolve_url()
    if resolved not in _ENGINES:
        return create_engine(url)
    return _ENGINES[resolved]


def get_session_maker(url: str | None = None) -> sessionmaker:
    """Get the sessionmaker for the given URL (or default)."""
    resolved = url or _DEFAULT_URL or _resolve_url()
    if resolved not in _SESSION_MAKERS:
        create_engine(url)
    return _SESSION_MAKERS[resolved]


@contextmanager
def get_session(url: str | None = None) -> Generator[Session, None, None]:
    """Get a database session as a context manager.

    Usage::

        with get_session() as session:
            scripts = session.query(ScriptModel).all()

    Parameters
    ----------
    url:
        Database URL.  Defaults to the default engine URL.
    """
    maker = get_session_maker(url)
    session: Session = maker()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(url: str | None = None, echo: bool = False) -> None:
    """Create all tables (idempotent).

    Call this once at application startup or in CLI ``__main__``.
    """
    engine = create_engine(url, echo=echo)
    Base.metadata.create_all(engine)
