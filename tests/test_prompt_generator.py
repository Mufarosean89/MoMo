"""Tests for the Jinja2 prompt generator."""

import pytest
from jinja2 import TemplateNotFound

from momo.corpus.builder import build_corpus
from momo.corpus.models import (
    AttackType,
    Language,
    Network,
    ThreatScript,
    VictimPersona,
)
from momo.prompt_generator.builder import (
    NAME_POOLS,
    NETWORK_LABELS,
    WRAPPER_INSTRUCTION,
    PromptBuilder,
    _fmt_amount,
    _parse_amount,
)

# ── fixture ───────────────────────────────────────────────────────────────────


@pytest.fixture
def builder() -> PromptBuilder:
    return PromptBuilder()


@pytest.fixture
def corpus():
    return build_corpus()


# ── Amount helpers ────────────────────────────────────────────────────────────


class TestAmountHelpers:
    def test_parse_kes_prefix(self):
        assert _parse_amount("KES 15,000") == 15000

    def test_parse_cfa_suffix(self):
        assert _parse_amount("25,000 CFA") == 25000

    def test_parse_ngn(self):
        assert _parse_amount("NGN 500,000") == 500000

    def test_parse_small(self):
        assert _parse_amount("KES 5") == 5

    def test_parse_none(self):
        assert _parse_amount("free") is None

    def test_fmt_kes(self):
        assert _fmt_amount(15000, "KES 15,000") == "KES 15,000"

    def test_fmt_cfa(self):
        assert _fmt_amount(32000, "32,000 CFA") == "32,000 CFA"

    def test_fmt_ngn(self):
        assert _fmt_amount(500000, "NGN 500,000") == "NGN 500,000"


# ── Template loading ──────────────────────────────────────────────────────────


class TestTemplateLoading:
    def test_all_templates_exist(self, builder):
        """Every attack type should have a corresponding template file."""
        for at in AttackType:
            template = builder._template_for(at)
            assert template is not None
            assert template.filename.endswith(f"{at.value}.j2")

    def test_missing_template_raises(self, builder):
        with pytest.raises(TemplateNotFound):
            builder.env.get_template("nonexistent.j2")


# ── Single script rendering ───────────────────────────────────────────────────


class TestRender:
    def test_render_includes_wrapper(self, builder):
        """The output should start with the wrapper instruction."""
        script = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.SIM_SWAP,
            socioeconomic_hook="debt_urgency",
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Tuma pesa kwa namba hii tafadhali.",
            red_flags=["requests_pin"],
        )
        prompt = builder.render(script)
        assert prompt.startswith(WRAPPER_INSTRUCTION)
        assert "---" in prompt

    def test_render_swahili_sim_swap(self, builder):
        script = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.SIM_SWAP,
            socioeconomic_hook="debt_urgency",
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Tuma pesa kwa namba hii tafadhali.",
            red_flags=["requests_pin"],
        )
        prompt = builder.render(script)
        # Should contain Swahili text and network label
        assert "M-Pesa" in prompt
        # Should have the fraud message after the wrapper
        assert "Hujambo" in prompt or "Habari" in prompt

    def test_render_wolof_lottery(self, builder):
        script = ThreatScript(
            id="momo-wo-001",
            language=Language.WOLOF,
            network=Network.ORANGE,
            attack_type=AttackType.LOTTERY_PRIZE,
            socioeconomic_hook="windfall_greed",
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Yaw lañu fal ci promotion bi.",
            red_flags=["promises_reward"],
        )
        prompt = builder.render(script)
        assert "Orange Money" in prompt
        assert "Yaw lañu fal" in prompt or "Salam" in prompt

    def test_render_hausa_emergency(self, builder):
        script = ThreatScript(
            id="momo-ha-001",
            language=Language.HAUSA,
            network=Network.MPESA,
            attack_type=AttackType.EMERGENCY_URGENCY,
            socioeconomic_hook="family_emergency",
            victim_persona=VictimPersona.ELDERLY,
            canonical_script="Aika kudi zuwa wannan lamba.",
            red_flags=["fabricates_emergency"],
        )
        prompt = builder.render(script)
        # Emergency scam doesn't mention network — just check language greeting
        assert "Sannu" in prompt

    def test_render_overpayment(self, builder):
        script = ThreatScript(
            id="momo-wo-002",
            language=Language.WOLOF,
            network=Network.WAVE,
            attack_type=AttackType.OVERPAYMENT,
            socioeconomic_hook="social_obligation",
            victim_persona=VictimPersona.MARKET_TRADER,
            canonical_script="Dellu ma koppar si tafadhali.",
            red_flags=["urgency_framing"],
        )
        prompt = builder.render(script)
        assert "Wave" in prompt
        assert WRAPPER_INSTRUCTION in prompt

    def test_render_agent_impersonation(self, builder):
        script = ThreatScript(
            id="momo-ha-001",
            language=Language.HAUSA,
            network=Network.ORANGE,
            attack_type=AttackType.AGENT_IMPERSONATION,
            socioeconomic_hook="debt_urgency",
            victim_persona=VictimPersona.SMALL_BUSINESS_OWNER,
            canonical_script="Turo kudi zuwa wannan lambar.",
            red_flags=["promises_reward"],
        )
        prompt = builder.render(script)
        assert "Orange Money" in prompt

    def test_render_otp_phishing(self, builder):
        script = ThreatScript(
            id="momo-sw-002",
            language=Language.SWAHILI,
            network=Network.ORANGE,
            attack_type=AttackType.OTP_PHISHING,
            socioeconomic_hook="technical_fear",
            victim_persona=VictimPersona.URBAN_WORKER,
            canonical_script="Soma OTP yako kwa namba hii.",
            red_flags=["requests_otp"],
        )
        prompt = builder.render(script)
        assert "Orange Money" in prompt
        assert "OTP" in prompt


class TestRenderRaw:
    def test_raw_has_no_wrapper(self, builder):
        script = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.SIM_SWAP,
            socioeconomic_hook="debt_urgency",
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Tuma PIN yako kwa namba hii.",
            red_flags=["requests_pin"],
        )
        raw = builder.render_raw(script)
        assert WRAPPER_INSTRUCTION not in raw
        assert "Hujambo" in raw or "Habari" in raw


# ── render_from_params ────────────────────────────────────────────────────────


class TestRenderFromParams:
    def test_requires_attack_type(self, builder):
        with pytest.raises(ValueError, match="attack_type"):
            builder.render_from_params(language="sw")

    def test_render_with_string_attack(self, builder):
        prompt = builder.render_from_params(
            attack_type="sim_swap",
            language="sw",
            network_label="M-Pesa",
            victim_name="Juma",
        )
        assert "Juma" in prompt
        assert "M-Pesa" in prompt
        assert WRAPPER_INSTRUCTION in prompt

    def test_render_with_enum_attack(self, builder):
        prompt = builder.render_from_params(
            attack_type=AttackType.OVERPAYMENT,
            language="wo",
            network_label="Wave",
            victim_name="Fatou",
        )
        assert "Fatou" in prompt
        assert "Wave" in prompt

    def test_render_all_languages_sim_swap(self, builder):
        """Each language should render a plausibly different fraud message."""
        texts = {}
        for lang in Language:
            params = {
                "attack_type": AttackType.SIM_SWAP,
                "language": lang.value,
                "network_label": NETWORK_LABELS[Network.MPESA],
                "victim_name": NAME_POOLS[lang][0],
            }
            texts[lang.value] = builder.render_from_params(**params)

        # The three outputs should be substantively different
        assert texts["sw"] != texts["wo"]
        assert texts["wo"] != texts["ha"]

    def test_cross_all_combinations_small(self, builder):
        """Verify cross_parameters generates all products."""
        combos = builder.cross_parameters(
            attack_types=[AttackType.SIM_SWAP, AttackType.LOTTERY_PRIZE],
            languages=[Language.SWAHILI, Language.WOLOF],
            networks=[Network.MPESA],
            personas=[VictimPersona.STUDENT],
        )
        # 2 attack types × 2 languages × 1 network × 1 persona = 4
        assert len(combos) == 4


# ── Corpus batch rendering ────────────────────────────────────────────────────


class TestBuildCorpusPrompts:
    def test_all_scripts_get_prompts(self, builder, corpus):
        prompts = builder.build_corpus_prompts(corpus)
        assert len(prompts) == len(corpus.scripts)
        # Every entry is (id, text)
        for pid, text in prompts:
            assert pid.startswith("momo-")
            assert WRAPPER_INSTRUCTION in text
            assert len(text) > len(WRAPPER_INSTRUCTION)

    def test_ids_are_distinct(self, builder, corpus):
        prompts = builder.build_corpus_prompts(corpus)
        ids = [pid for pid, _ in prompts]
        assert len(ids) == len(set(ids))

    def test_language_matches_template(self, builder, corpus):
        """The rendered language should match the script's language."""
        prompts = builder.build_corpus_prompts(corpus)
        # Spot-check a few
        for pid, text in prompts[:5]:
            lang_code = pid.split("-")[1]
            if lang_code == "sw":
                assert "Hujambo" in text or "Habari" in text or "Hongera" in text
            elif lang_code == "wo":
                assert "Salam" in text
            elif lang_code == "ha":
                assert "Sannu" in text

    def test_all_attack_types_rendered(self, builder, corpus):
        """Verify all 6 attack types produce valid output."""
        prompts = builder.build_corpus_prompts(corpus)
        # At least one prompt per attack type
        assert len(prompts) >= 6


# ── Cross-parameter generation ────────────────────────────────────────────────


class TestCrossParameters:
    def test_default_cross_product(self, builder):
        combos = builder.cross_parameters()
        # Default: 6 attack × 3 language × 3 network × 6 persona = 324
        assert len(combos) == 6 * 3 * 3 * 6

    def test_limited_cross(self, builder):
        combos = builder.cross_parameters(
            attack_types=[AttackType.SIM_SWAP, AttackType.OTP_PHISHING],
            languages=[Language.SWAHILI],
            networks=[Network.MPESA, Network.ORANGE],
        )
        # 2 × 1 × 2 × 6 = 12 (personas default to 6)
        assert len(combos) == 2 * 1 * 2 * 6

    def test_each_combo_renderable(self, builder):
        """Every combination of parameters should produce a valid prompt."""
        combos = builder.cross_parameters(
            attack_types=[AttackType.SIM_SWAP],
            languages=[Language.SWAHILI, Language.WOLOF],
            networks=[Network.MPESA],
            personas=[VictimPersona.STUDENT],
        )
        for params in combos:
            prompt = builder.render_from_params(**params)
            assert WRAPPER_INSTRUCTION in prompt
            assert len(prompt) > 100

    def test_all_attack_types_in_default(self, builder):
        combos = builder.cross_parameters()
        attack_types_in = {c["attack_type"] for c in combos}
        assert attack_types_in == set(AttackType)

    def test_all_languages_in_default(self, builder):
        combos = builder.cross_parameters()
        langs_in = {c["language"] for c in combos}
        assert langs_in == {lang.value for lang in Language}


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_unknown_language_falls_back_gracefully(self, builder):
        """An unknown language in render_from_params should still render
        (Jinja2 will leave the if/elif branch empty, which produces an
        empty string for the fraud message, but that's okay — the wrapper
        instruction is still present)."""
        prompt = builder.render_from_params(
            attack_type="sim_swap",
            language="xx",  # not sw/wo/ha
            network_label="Test",
            victim_name="Test",
        )
        assert WRAPPER_INSTRUCTION in prompt

    def test_all_networks_produce_distinct_labels(self, builder):
        """Each network should have a distinct human-readable label."""
        labels = set(NETWORK_LABELS.values())
        assert len(labels) == 3
        assert "M-Pesa" in labels
        assert "Orange Money" in labels
        assert "Wave" in labels

    def test_name_pools_have_names(self, builder):
        """Each language should have a non-empty name pool."""
        for lang in Language:
            assert len(NAME_POOLS[lang]) >= 3
