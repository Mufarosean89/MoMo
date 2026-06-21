"""Alembic environment configuration.

Loads the SQLAlchemy models from ``momo.corpus.db.models`` and
supports both SQLite (default) and Postgres (via DATABASE_URL env var).

Usage::

    # Create a new migration
    alembic revision --autogenerate -m "description"

    # Apply migrations
    alembic upgrade head

    # Rollback
    alembic downgrade -1
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

# Alembic Config object
config = context.config

# Set up Python logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Import all models so Alembic can detect them
from momo.corpus.db.models import Base  # noqa: E402

target_metadata = Base.metadata

# ── Override sqlalchemy.url from environment ──────────────────────────────────

import os  # noqa: E402

database_url = os.environ.get(
    "MOMO_DATABASE_URL",
    os.environ.get("DATABASE_URL", config.get_main_option("sqlalchemy.url")),
)
config.set_main_option("sqlalchemy.url", database_url)


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    Configures the context with just a URL and not an Engine. Calls to
    ``context.execute()`` emit the given SQL string.
    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    Creates an Engine and associates a connection with the context.
    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
