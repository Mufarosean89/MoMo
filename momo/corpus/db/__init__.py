"""Database persistence layer for the MoMo threat corpus.

Provides SQLAlchemy ORM models, connection management, and a repository
pattern for CRUD operations.  Supports SQLite (dev) and Postgres (prod)
via Alembic migrations.

Usage::

    from momo.corpus.db.repository import CorpusRepository
    from momo.corpus.db.connection import get_session

    with get_session() as session:
        repo = CorpusRepository(session)
        scripts = repo.list_scripts(language="sw")
"""

from momo.corpus.db.connection import (
    create_engine,
    get_session,
    init_db,
)
from momo.corpus.db.models import (
    EvalRunModel,
    ScriptModel,
    ScriptVariantModel,
)
from momo.corpus.db.repository import CorpusRepository

__all__ = [
    "CorpusRepository",
    "EvalRunModel",
    "ScriptModel",
    "ScriptVariantModel",
    "create_engine",
    "get_session",
    "init_db",
]
