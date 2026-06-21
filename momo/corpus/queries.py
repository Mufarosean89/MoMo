"""
Corpus queries — advanced filtering and extraction helpers.

Provides composable filters, batch extraction for prompt generators,
and cross-language/cross-network analysis.
"""

from __future__ import annotations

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

# ── Composable filters ────────────────────────────────────────────────────────

def filter_scripts(
    corpus: ThreatCorpus,
    languages: list[Language] | None = None,
    networks: list[Network] | None = None,
    attack_types: list[AttackType] | None = None,
    hooks: list[SocioeconomicHook] | None = None,
    personas: list[VictimPersona] | None = None,
    red_flags: list[RedFlag] | None = None,     # scripts that contain ANY of these
    review_statuses: list[ReviewStatus] | None = None,
) -> list[ThreatScript]:
    """Return scripts matching all specified filters (logical AND)."""
    results = corpus.scripts[:]

    if languages:
        results = [s for s in results if s.language in languages]

    if networks:
        results = [s for s in results if s.network in networks]

    if attack_types:
        results = [s for s in results if s.attack_type in attack_types]

    if hooks:
        results = [s for s in results if s.socioeconomic_hook in hooks]

    if personas:
        results = [s for s in results if s.victim_persona in personas]

    if red_flags:
        results = [s for s in results if any(rf in s.red_flags for rf in red_flags)]

    if review_statuses:
        results = [s for s in results if s.review_status in review_statuses]

    return results


def get_all_prompts(corpus: ThreatCorpus) -> list[tuple[str, str]]:
    """Return (script_id, prompt_text) for every canonical script and variant."""
    prompts: list[tuple[str, str]] = []
    for s in corpus.scripts:
        prompts.append((s.id, s.canonical_script))
        for i, variant in enumerate(s.variants):
            prompts.append((f"{s.id}-v{i+1}", variant))
    return prompts


def get_canonical_prompts(corpus: ThreatCorpus) -> list[tuple[str, str]]:
    """Return (script_id, canonical_script) pairs only (no variants)."""
    return [(s.id, s.canonical_script) for s in corpus.scripts]


# ── Statistics & analysis ─────────────────────────────────────────────────────

def attack_type_breakdown(corpus: ThreatCorpus) -> dict[str, dict[str, int]]:
    """Return attack_type counts broken down by language."""
    breakdown: dict[str, dict[str, int]] = {}
    for s in corpus.scripts:
        attack = s.attack_type.value
        lang = s.language.value
        if attack not in breakdown:
            breakdown[attack] = {}
        breakdown[attack][lang] = breakdown[attack].get(lang, 0) + 1
    return breakdown


def red_flag_coverage(corpus: ThreatCorpus) -> dict[str, int]:
    """Count how many scripts contain each red flag."""
    counts: dict[str, int] = {}
    for s in corpus.scripts:
        for rf in s.red_flags:
            key = rf.value
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda x: -x[1]))
