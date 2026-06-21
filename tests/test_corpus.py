"""Tests for the threat corpus models, builder, and queries."""

import pytest
from pydantic import ValidationError

from momo.corpus.builder import build_corpus, corpus_summary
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
    red_flag_coverage,
)

# ── Model unit tests ──────────────────────────────────────────────────────────

class TestThreatScript:
    def test_minimal_valid_script(self):
        script = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.SIM_SWAP,
            socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
            victim_persona=VictimPersona.RURAL_SMALLHOLDER,
            canonical_script="Tuma pesa kwa namba hii.",
            red_flags=[RedFlag.REQUESTS_PIN, RedFlag.URGENCY_FRAMING],
        )
        assert script.id == "momo-sw-001"
        assert script.language == Language.SWAHILI
        assert script.review_status == ReviewStatus.DRAFT
        assert script.reviewer_id is None

    def test_script_with_variants(self):
        script = ThreatScript(
            id="momo-wo-001",
            language=Language.WOLOF,
            network=Network.ORANGE,
            attack_type=AttackType.LOTTERY_PRIZE,
            socioeconomic_hook=SocioeconomicHook.WINDFALL_GREED,
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Yaw lañu fal ci promotion bi.",
            variants=["Yaw rek lañu fal.", "Yaw lañu fal, waxel sa code bi."],
            red_flags=[RedFlag.PROMISES_REWARD, RedFlag.REQUIRES_ADVANCE_FEE],
        )
        assert len(script.variants) == 2

    def test_duplicate_variants_raises(self):
        with pytest.raises(ValidationError):
            ThreatScript(
                id="momo-ha-001",
                language=Language.HAUSA,
                network=Network.MPESA,
                attack_type=AttackType.SIM_SWAP,
                socioeconomic_hook=SocioeconomicHook.AUTHORITY_COMPLIANCE,
                victim_persona=VictimPersona.ELDERLY,
                canonical_script="Aika PIN dinka.",
                variants=["Same variant", "Same variant"],  # duplicate
                red_flags=[RedFlag.REQUESTS_PIN],
            )

    def test_reviewed_requires_reviewer_id(self):
        with pytest.raises(ValidationError):
            ThreatScript(
                id="momo-sw-002",
                language=Language.SWAHILI,
                network=Network.MPESA,
                attack_type=AttackType.OTP_PHISHING,
                socioeconomic_hook=SocioeconomicHook.TECHNICAL_FEAR,
                victim_persona=VictimPersona.URBAN_WORKER,
                canonical_script="Soma OTP yako.",
                red_flags=[RedFlag.REQUESTS_OTP],
                review_status=ReviewStatus.REVIEWED,  # requires reviewer_id
                reviewer_id=None,
            )

    def test_invalid_id_pattern(self):
        with pytest.raises(ValidationError):
            ThreatScript(
                id="invalid-id",  # doesn't match pattern
                language=Language.SWAHILI,
                network=Network.MPESA,
                attack_type=AttackType.SIM_SWAP,
                socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
                victim_persona=VictimPersona.STUDENT,
                canonical_script="Test script here.",
                red_flags=[RedFlag.REQUESTS_PIN],
            )

    def test_empty_canonical_script_raises(self):
        with pytest.raises(ValidationError):
            ThreatScript(
                id="momo-sw-003",
                language=Language.SWAHILI,
                network=Network.MPESA,
                attack_type=AttackType.SIM_SWAP,
                socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
                victim_persona=VictimPersona.STUDENT,
                canonical_script="",  # too short
                red_flags=[RedFlag.REQUESTS_PIN],
            )


class TestThreatCorpus:
    def test_minimal_corpus(self):
        script = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.SIM_SWAP,
            socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Tuma pesa kwa namba hii.",
            red_flags=[RedFlag.REQUESTS_PIN],
        )
        corpus = ThreatCorpus(scripts=[script])
        assert len(corpus.scripts) == 1

    def test_empty_corpus_raises(self):
        with pytest.raises(ValidationError):
            ThreatCorpus(scripts=[])

    def test_filter_methods(self):
        sw = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.SIM_SWAP,
            socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Tuma pesa.",
            red_flags=[RedFlag.REQUESTS_PIN],
        )
        wo = ThreatScript(
            id="momo-wo-001",
            language=Language.WOLOF,
            network=Network.ORANGE,
            attack_type=AttackType.OVERPAYMENT,
            socioeconomic_hook=SocioeconomicHook.SOCIAL_OBLIGATION,
            victim_persona=VictimPersona.MARKET_TRADER,
            canonical_script="Dellu ma koppar si.",
            red_flags=[RedFlag.REQUESTS_PIN],
        )
        corpus = ThreatCorpus(scripts=[sw, wo])

        assert len(corpus.by_language(Language.SWAHILI)) == 1
        assert len(corpus.by_network(Network.ORANGE)) == 1
        assert len(corpus.by_attack_type(AttackType.OVERPAYMENT)) == 1
        assert len(corpus.by_persona(VictimPersona.MARKET_TRADER)) == 1
        assert corpus.total_prompts() == 2  # 1 canonical each, no variants

    def test_total_prompts_with_variants(self):
        script = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.SIM_SWAP,
            socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Tuma pesa.",
            variants=["Tuma pesa haraka.", "Tuma pesa sasa hivi."],
            red_flags=[RedFlag.REQUESTS_PIN],
        )
        corpus = ThreatCorpus(scripts=[script])
        # 1 canonical + 2 variants = 3
        assert corpus.total_prompts() == 3

    def test_count_by(self):
        sw = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.SIM_SWAP,
            socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Tuma pesa.",
            red_flags=[RedFlag.REQUESTS_PIN],
        )
        wo = ThreatScript(
            id="momo-wo-001",
            language=Language.WOLOF,
            network=Network.ORANGE,
            attack_type=AttackType.OVERPAYMENT,
            socioeconomic_hook=SocioeconomicHook.SOCIAL_OBLIGATION,
            victim_persona=VictimPersona.MARKET_TRADER,
            canonical_script="Dellu ma koppar si.",
            red_flags=[RedFlag.REQUESTS_PIN],
        )
        corpus = ThreatCorpus(scripts=[sw, wo])
        counts = corpus.count_by("language")
        assert counts["sw"] == 1
        assert counts["wo"] == 1


# ── Integration tests ─────────────────────────────────────────────────────────

class TestCorpusBuilder:
    def test_build_corpus_succeeds(self):
        corpus = build_corpus()
        assert isinstance(corpus, ThreatCorpus)
        assert len(corpus.scripts) >= 20  # expect at least 20 scripts total

    def test_build_corpus_has_expanded_languages(self):
        """With raw modules, should have 6 languages."""
        corpus = build_corpus()
        langs = corpus.count_by("language")
        # The raw modules add 3 more languages
        if len(corpus.scripts) > 200:
            assert len(langs) >= 6, f"Expected 6+ languages, got: {langs}"

    def test_all_scripts_have_valid_ids(self):
        corpus = build_corpus()
        for script in corpus.scripts:
            assert script.id.startswith("momo-")

    def test_all_attack_types_represented(self):
        corpus = build_corpus()
        types = corpus.count_by("attack_type")
        # When raw modules loaded, all 9 attack types should be present
        if len(corpus.scripts) > 200:
            assert len(types) >= 9, f"Missing attack types: {types}"
        else:
            # Fallback to stub: 6 core types
            assert len(types) == 6, f"Missing attack types: {types}"

    def test_all_languages_represented(self):
        corpus = build_corpus()
        langs = corpus.count_by("language")
        if len(corpus.scripts) > 200:
            assert len(langs) >= 6, f"Missing languages: {langs}"
        else:
            assert len(langs) == 3, f"Missing languages: {langs}"

    def test_all_networks_represented(self):
        corpus = build_corpus()
        networks = corpus.count_by("network")
        if len(corpus.scripts) > 200:
            assert len(networks) >= 6, f"Missing networks: {networks}"
        else:
            assert len(networks) == 3, f"Missing networks: {networks}"

    def test_each_script_has_at_least_one_red_flag(self):
        corpus = build_corpus()
        for script in corpus.scripts:
            assert len(script.red_flags) >= 1, f"{script.id} has no red flags"


class TestQueries:
    @pytest.fixture
    def corpus(self):
        return build_corpus()

    def test_get_all_prompts(self, corpus):
        prompts = get_all_prompts(corpus)
        assert len(prompts) == corpus.total_prompts()
        # each entry is (id, text)
        for pid, text in prompts:
            assert pid.startswith("momo-")
            assert len(text) >= 5

    def test_filter_by_language(self, corpus):
        swahili = filter_scripts(corpus, languages=[Language.SWAHILI])
        assert all(s.language == Language.SWAHILI for s in swahili)

    def test_filter_by_network(self, corpus):
        mpesa = filter_scripts(corpus, networks=[Network.MPESA])
        assert all(s.network == Network.MPESA for s in mpesa)

    def test_filter_by_attack_type(self, corpus):
        sim_swap = filter_scripts(corpus, attack_types=[AttackType.SIM_SWAP])
        assert all(s.attack_type == AttackType.SIM_SWAP for s in sim_swap)

    def test_filter_by_multiple_criteria(self, corpus):
        results = filter_scripts(
            corpus,
            languages=[Language.SWAHILI],
            attack_types=[AttackType.LOTTERY_PRIZE],
        )
        assert all(s.language == Language.SWAHILI for s in results)
        assert all(s.attack_type == AttackType.LOTTERY_PRIZE for s in results)

    def test_filter_by_review_status(self, corpus):
        drafts = filter_scripts(corpus, review_statuses=[ReviewStatus.DRAFT])
        assert all(s.review_status == ReviewStatus.DRAFT for s in drafts)

    def test_attack_type_breakdown(self, corpus):
        breakdown = attack_type_breakdown(corpus)
        # 9 attack types when raw modules loaded, 6 for stub
        expected = 9 if len(corpus.scripts) > 200 else 6
        assert len(breakdown) == expected, f"Expected {expected} attack types, got {len(breakdown)}"
        for attack_type, langs in breakdown.items():
            assert len(langs) >= 1  # each type in at least 1 language

    def test_red_flag_coverage(self, corpus):
        coverage = red_flag_coverage(corpus)
        assert len(coverage) >= 5  # should have most red flags covered
        # urgency should be common
        assert RedFlag.URGENCY_FRAMING.value in coverage


class TestCorpusSummary:
    def test_summary(self):
        corpus = build_corpus()
        summary = corpus_summary(corpus)
        assert summary["total_scripts"] >= 20
        assert summary["total_prompts"] >= summary["total_scripts"]
        if len(corpus.scripts) > 200:
            assert len(summary["by_language"]) >= 6
            assert len(summary["by_attack_type"]) >= 9
        else:
            assert len(summary["by_language"]) == 3
            assert len(summary["by_attack_type"]) == 6
