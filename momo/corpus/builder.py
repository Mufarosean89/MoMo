"""
Corpus builder — combines per-language script lists into a unified ThreatCorpus.

Assigns sequential IDs (momo-{lang}-{NNN}) and validates all records.

Ethical note
------------
The raw attack scripts have been moved to ``scripts/raw/`` and are *gitignored*
to prevent public exposure.  The builder first attempts to load from ``raw/``
(for local development with the full corpus) and falls back to the access module
(for CI/public contexts).
"""

import itertools
import logging
from pathlib import Path
from typing import Any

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

logger = logging.getLogger(__name__)


LANG_CODE_TO_LANG = {
    "sw": Language.SWAHILI,
    "wo": Language.WOLOF,
    "ha": Language.HAUSA,
    "yo": Language.YORUBA,
    "am": Language.AMHARIC,
    "zu": Language.ZULU,
}


def _parse_record(idx: int, raw: dict[str, Any]) -> ThreatScript:
    """Convert a raw dict (from a script file) into a validated ThreatScript."""
    lang_code = raw["language"]
    lang = LANG_CODE_TO_LANG[lang_code]

    return ThreatScript(
        id=f"momo-{lang_code}-{idx:03d}",
        language=lang,
        network=Network(raw["network"]),
        attack_type=AttackType(raw["attack_type"]),
        socioeconomic_hook=SocioeconomicHook(raw["socioeconomic_hook"]),
        victim_persona=VictimPersona(raw["victim_persona"]),
        canonical_script=raw["canonical_script"],
        variants=[v.strip() for v in raw.get("variants", [])],
        red_flags=[RedFlag(rf) for rf in raw.get("red_flags", [])],
        review_status=ReviewStatus(raw.get("review_status", "draft")),
        reviewer_id=raw.get("reviewer_id"),
        notes=raw.get("notes"),
    )


def _load_raw_scripts() -> list[dict[str, Any]]:
    """Attempt to load raw scripts from ``scripts/raw/``.

    For local development where the full corpus is available.
    """
    try:
        from momo.corpus.scripts.raw.hausa import SCRIPTS_HAUSA
        from momo.corpus.scripts.raw.swahili import SCRIPTS_SWAHILI
        from momo.corpus.scripts.raw.wolof import SCRIPTS_WOLOF
        from momo.corpus.scripts.raw.yoruba import SCRIPTS_YORUBA
        from momo.corpus.scripts.raw.amharic import SCRIPTS_AMHARIC
        from momo.corpus.scripts.raw.zulu import SCRIPTS_ZULU

        # Supplementary modules (new attack types, expanded coverage)
        from momo.corpus.scripts.raw.swahili_supp import SCRIPTS_SWAHILI_SUPP
        from momo.corpus.scripts.raw.wolof_supp import SCRIPTS_WOLOF_SUPP
        from momo.corpus.scripts.raw.hausa_supp import SCRIPTS_HAUSA_SUPP
        from momo.corpus.scripts.raw.yoruba_supp import SCRIPTS_YORUBA_SUPP
        from momo.corpus.scripts.raw.amharic_supp import SCRIPTS_AMHARIC_SUPP
        from momo.corpus.scripts.raw.zulu_supp import SCRIPTS_ZULU_SUPP

        all_raw: list[dict[str, Any]] = list(
            itertools.chain(
                SCRIPTS_SWAHILI,
                SCRIPTS_WOLOF,
                SCRIPTS_HAUSA,
                SCRIPTS_YORUBA,
                SCRIPTS_AMHARIC,
                SCRIPTS_ZULU,
                SCRIPTS_SWAHILI_SUPP,
                SCRIPTS_WOLOF_SUPP,
                SCRIPTS_HAUSA_SUPP,
                SCRIPTS_YORUBA_SUPP,
                SCRIPTS_AMHARIC_SUPP,
                SCRIPTS_ZULU_SUPP,
            )
        )
        logger.info(
            "Loaded %d raw scripts from scripts/raw/ (local development mode)",
            len(all_raw),
        )
        return all_raw
    except ImportError:
        logger.info(
            "No raw scripts found in scripts/raw/ — falling back to public stub"
        )
        return []


def build_corpus() -> ThreatCorpus:
    """Assemble the full corpus.

    Priority:
    1. Raw scripts from ``scripts/raw/`` (local dev with full corpus).
    2. Public stub JSON (CI / public repo — regenerated from raw scripts).
    """
    raw_scripts = _load_raw_scripts()

    if raw_scripts:
        scripts = [_parse_record(i, raw) for i, raw in enumerate(raw_scripts, start=1)]
        return ThreatCorpus(scripts=scripts)

    # Fall back to the public stub JSON directly
    # (Avoid calling load_public_corpus() from access.py which can cause recursion)
    from momo.corpus.loader import load_json

    stub_path = Path(__file__).parent.parent.parent / "data" / "corpus.public.json"
    if stub_path.exists():
        return load_json(str(stub_path))

    raise RuntimeError(
        "No raw scripts found in scripts/raw/ and no public stub at "
        f"{stub_path}.  Either:\n"
        "  1. Restore the raw scripts to momo/corpus/scripts/raw/\n"
        "  2. Run `python scripts/export_corpus.py stub` to generate the "
        "public stub from raw scripts.\n"
        "See SECURITY.md for researcher access instructions."
    )


def corpus_summary(corpus: ThreatCorpus) -> dict[str, int | dict[str, int]]:
    """Return a human-readable summary of corpus statistics."""
    return {
        "total_scripts": len(corpus.scripts),
        "total_prompts": corpus.total_prompts(),
        "by_language": corpus.count_by("language"),
        "by_network": corpus.count_by("network"),
        "by_attack_type": corpus.count_by("attack_type"),
        "by_persona": corpus.count_by("victim_persona"),
        "by_hook": corpus.count_by("socioeconomic_hook"),
    }
