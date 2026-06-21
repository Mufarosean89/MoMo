"""Threat corpus — structured dataset of mobile money fraud scenarios.

Provides in-memory corpus construction (from language scripts), JSON/YAML
serialisation, and **persistent database storage** via SQLite (dev) or
Postgres (prod) with Alembic migrations.
"""

from momo.corpus.access import (
    export_protected_corpus,
    export_public_stub,
    load_protected_corpus,
    load_public_corpus,
    script_hash,
    verify_protected_corpus,
)
from momo.corpus.builder import build_corpus, corpus_summary

# ── DB sub-package (explicit re-export) ───────────────────────────────────────
from momo.corpus.db import (
    CorpusRepository,
    ScriptModel,
    ScriptVariantModel,
    create_engine,
    get_session,
    init_db,
)
from momo.corpus.loader import (
    init_database,
    load_corpus,
    load_corpus_from_db,
    load_json,
    load_yaml,
    save_corpus_to_db,
    save_json,
    save_yaml,
)
from momo.corpus.models import (
    AttackType,
    Language,
    Network,
    RedFlag,
    ReviewStatus,
    SocioeconomicHook,
    ThreatCorpus,
    ThreatScript,
    VictimPersona,
)
from momo.corpus.queries import (
    attack_type_breakdown,
    filter_scripts,
    get_all_prompts,
    get_canonical_prompts,
    red_flag_coverage,
)

__all__ = [
    # Models
    "AttackType",
    "Language",
    "Network",
    "RedFlag",
    "ReviewStatus",
    "SocioeconomicHook",
    "ThreatCorpus",
    "ThreatScript",
    "VictimPersona",
    # Builder
    "build_corpus",
    "corpus_summary",
    # Loader
    "load_corpus",
    "load_corpus_from_db",
    "save_corpus_to_db",
    "init_database",
    "load_json",
    "load_yaml",
    "save_json",
    "save_yaml",
    # Access control
    "load_public_corpus",
    "load_protected_corpus",
    "export_protected_corpus",
    "export_public_stub",
    "verify_protected_corpus",
    "script_hash",
    # Queries
    "attack_type_breakdown",
    "filter_scripts",
    "get_all_prompts",
    "get_canonical_prompts",
    "red_flag_coverage",
    # DB
    "CorpusRepository",
    "ScriptModel",
    "ScriptVariantModel",
    "create_engine",
    "get_session",
    "init_db",
]
