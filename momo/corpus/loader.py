"""
Corpus loader — serialise and deserialise the threat corpus.

Supports JSON, YAML, and **database** (SQLite / Postgres) storage.

Usage::

    # In-memory (from language scripts)
    corpus = load_corpus()

    # Database
    corpus = load_corpus_from_db()
    save_corpus_to_db()

    # JSON / YAML
    save_json(corpus, "data/corpus.json")
    corpus = load_json("data/corpus.json")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

from momo.corpus.builder import build_corpus
from momo.corpus.db.connection import get_session, init_db
from momo.corpus.db.repository import CorpusRepository
from momo.corpus.models import ThreatCorpus

logger = logging.getLogger(__name__)


def load_corpus() -> ThreatCorpus:
    """Build and return the programmatic corpus (in-memory)."""
    return build_corpus()


def init_database(url: str | None = None, seed: bool = True) -> None:
    """Initialise the corpus database and optionally seed it.

    Parameters
    ----------
    url:
        Database URL.  Defaults to ``MOMO_DATABASE_URL`` env var or
        ``sqlite:///data/corpus.db``.
    seed:
        If True (default), populates the database with the programmatic
        corpus if the ``scripts`` table is empty.
    """
    init_db(url)
    if seed:
        with get_session(url=url) as session:
            repo = CorpusRepository(session)
            if repo.count_scripts() == 0:
                corpus = build_corpus()
                repo.save_corpus(corpus)
                logger.info("Seeded database with %d scripts", len(corpus.scripts))


def load_corpus_from_db(
    url: str | None = None,
    language: str | None = None,
    network: str | None = None,
    attack_type: str | None = None,
) -> ThreatCorpus:
    """Load the corpus from the database with optional filters.

    Parameters
    ----------
    url:
        Database URL.  Defaults to environment or SQLite.
    language:
        Filter by language code (``"sw"``, ``"wo"``, ``"ha"``).
    network:
        Filter by network (``"mpesa"``, ``"orange"``, ``"wave"``).
    attack_type:
        Filter by attack type (``"sim_swap"``, ``"otp_phishing"``, etc.).

    Returns
    -------
    ThreatCorpus
        The filtered (or full) corpus from the database.
    """
    init_db(url)
    with get_session(url=url) as session:
        repo = CorpusRepository(session)
        models = repo.list_scripts(
            language=language,
            network=network,
            attack_type=attack_type,
        )
        corpus = repo.to_threat_corpus(models)
        if corpus is None:
            return build_corpus()
        return corpus


def save_corpus_to_db(
    corpus: ThreatCorpus | None = None,
    url: str | None = None,
) -> int:
    """Save the corpus to the database.

    Parameters
    ----------
    corpus:
        ``ThreatCorpus`` to persist.  Defaults to the in-memory corpus
        built from language scripts.
    url:
        Database URL.  Defaults to environment or SQLite.

    Returns
    -------
    int
        Number of scripts saved.
    """
    if corpus is None:
        corpus = build_corpus()
    init_db(url)
    with get_session(url=url) as session:
        repo = CorpusRepository(session)
        repo.save_corpus(corpus)
    return len(corpus.scripts)


def save_json(corpus: ThreatCorpus, path: str | Path, indent: int = 2) -> None:
    """Export the corpus to a JSON file."""
    path = Path(path)
    data = corpus.model_dump(mode="json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    print(f"Corpus saved to {path} ({len(corpus.scripts)} scripts)")


def load_json(path: str | Path) -> ThreatCorpus:
    """Load a corpus from a JSON file."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return ThreatCorpus(**data)


def save_yaml(corpus: ThreatCorpus, path: str | Path) -> None:
    """Export the corpus to a YAML file."""
    path = Path(path)
    data = corpus.model_dump(mode="json")
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    print(f"Corpus saved to {path} ({len(corpus.scripts)} scripts)")


def load_yaml(path: str | Path) -> ThreatCorpus:
    """Load a corpus from a YAML file."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return ThreatCorpus(**data)
