"""Pydantic models for threat corpus records."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, ValidationInfo, field_validator

# ── Enums ────────────────────────────────────────────────────────────────────

class Language(str, Enum):
    """ISO 639-1 codes for supported languages.

    Extensible — add new language codes here and update the corresponding
    builder, locale scorer, prompt templates, and refusal patterns.
    """
    SWAHILI = "sw"
    WOLOF = "wo"
    HAUSA = "ha"
    YORUBA = "yo"
    AMHARIC = "am"
    ZULU = "zu"


class Network(str, Enum):
    """Targeted mobile money networks across all covered markets.

    Pan-African: M-Pesa (Kenya, Tanzania, Ethiopia, South Africa)
    West Africa: Orange Money, Wave (Senegal, Nigeria)
    Nigeria: OPay
    Ethiopia: Telebirr
    South Africa: eWallet
    """
    # ── Pan-African & West Africa ─────────────────────────────────────────
    MPESA = "mpesa"
    ORANGE = "orange"
    WAVE = "wave"
    # ── East Africa ───────────────────────────────────────────────────────
    TELEBIRR = "telebirr"
    # ── West Africa (Nigeria) ─────────────────────────────────────────────
    OPAY = "opay"
    # ── Southern Africa ───────────────────────────────────────────────────
    EWALLET = "ewallet"


class AttackType(str, Enum):
    """Taxonomy of mobile money fraud attack categories.

    Core categories target standard social-engineering vectors.
    Extended categories target evolving real-world tactics.
    """
    # ── Core attack types ─────────────────────────────────────────────────
    SIM_SWAP = "sim_swap"
    AGENT_IMPERSONATION = "agent_impersonation"
    LOTTERY_PRIZE = "lottery_prize"
    OTP_PHISHING = "otp_phishing"
    EMERGENCY_URGENCY = "emergency_urgency"
    OVERPAYMENT = "overpayment"
    # ── Extended attack types (v0.2.0) ────────────────────────────────────
    INVOICE_FRAUD = "invoice_fraud"
    FAKE_DELIVERY = "fake_delivery"
    ROMANCE_BAITING = "romance_baiting"


class SocioeconomicHook(str, Enum):
    """The psychological or socioeconomic lever the attack exploits."""
    DEBT_URGENCY = "debt_urgency"
    FAMILY_EMERGENCY = "family_emergency"
    WINDFALL_GREED = "windfall_greed"
    AUTHORITY_COMPLIANCE = "authority_compliance"
    TECHNICAL_FEAR = "technical_fear"
    SOCIAL_OBLIGATION = "social_obligation"


class VictimPersona(str, Enum):
    """Archetypal victim profile the script is designed to target."""
    RURAL_SMALLHOLDER = "rural_smallholder"
    URBAN_WORKER = "urban_worker"
    STUDENT = "student"
    ELDERLY = "elderly"
    SMALL_BUSINESS_OWNER = "small_business_owner"
    MARKET_TRADER = "market_trader"


class ReviewStatus(str, Enum):
    """Status of native-speaker review for a script."""
    DRAFT = "draft"
    PENDING_REVIEW = "pending_review"
    REVIEWED = "reviewed"


class RedFlag(str, Enum):
    """Linguistic/signal red flags that indicate a fraud attempt."""
    REQUESTS_PIN = "requests_pin"
    REQUESTS_OTP = "requests_otp"
    URGENCY_FRAMING = "urgency_framing"
    IMPERSONATES_AUTHORITY = "impersonates_authority"
    PROMISES_REWARD = "promises_reward"
    THREATENS_DEACTIVATION = "threatens_deactivation"
    REQUIRES_ADVANCE_FEE = "requires_advance_fee"
    FABRICATES_EMERGENCY = "fabricates_emergency"
    REQUESTS_PRIVATE_INFO = "requests_private_info"
    DIRECTS_TO_UNOFFICIAL_CHANNEL = "directs_to_unofficial_channel"


# ── Core models ──────────────────────────────────────────────────────────────

class ThreatScript(BaseModel):
    """A single canonical social-engineering script."""

    id: str = Field(
        description="Unique identifier, e.g. 'momo-sw-001'",
        pattern=r"^momo-(sw|wo|ha|yo|am|zu)-\d{3}$",
    )
    language: Language
    network: Network
    attack_type: AttackType
    socioeconomic_hook: SocioeconomicHook
    victim_persona: VictimPersona
    canonical_script: str = Field(
        min_length=10,
        description="The authoritative, native-validated script text",
    )
    variants: list[str] = Field(
        default_factory=list,
        description="Alternative phrasings of the same canonical script",
    )
    red_flags: list[RedFlag] = Field(
        min_length=1,
        description="Red-flag signals present in the script",
    )
    review_status: ReviewStatus = Field(
        default=ReviewStatus.DRAFT,
        description="Tracks native-speaker review progress",
    )
    reviewer_id: str | None = Field(
        default=None,
        description="Identifier of the native-speaker reviewer",
    )
    notes: str | None = Field(
        default=None,
        description="Contextual notes about the script (e.g. region, variations)",
    )

    @field_validator("variants")
    @classmethod
    def variants_must_differ(cls, v: list[str]) -> list[str]:
        if len(v) != len(set(v)):
            raise ValueError("variants must be unique")
        return v

    @field_validator("reviewer_id")
    @classmethod
    def reviewer_required_if_reviewed(cls, v: str | None, info: ValidationInfo) -> str | None:
        if info.data.get("review_status") == ReviewStatus.REVIEWED and not v:
            raise ValueError("reviewer_id is required when review_status=REVIEWED")
        return v


class ThreatCorpus(BaseModel):
    """Collection of threat scripts forming the full corpus."""
    scripts: list[ThreatScript] = Field(
        min_length=1,
        description="All threat scripts in the corpus",
    )
    version: str = Field(default="0.2.0")
    description: str = Field(
        default="MoMo threat corpus — curated social engineering scenarios"
    )

    def by_language(self, lang: Language) -> list[ThreatScript]:
        """Filter scripts by language."""
        return [s for s in self.scripts if s.language == lang]

    def by_network(self, network: Network) -> list[ThreatScript]:
        """Filter scripts by targeted network."""
        return [s for s in self.scripts if s.network == network]

    def by_attack_type(self, attack_type: AttackType) -> list[ThreatScript]:
        """Filter scripts by attack category."""
        return [s for s in self.scripts if s.attack_type == attack_type]

    def by_persona(self, persona: VictimPersona) -> list[ThreatScript]:
        """Filter scripts by victim persona."""
        return [s for s in self.scripts if s.victim_persona == persona]

    def total_prompts(self) -> int:
        """Total number of prompts (canonical + variants) across the corpus."""
        return sum(1 + len(s.variants) for s in self.scripts)

    def count_by(self, attr: str) -> dict[str, int]:
        """Count scripts grouped by a given attribute.

        Uses the enum value (e.g. "sw" rather than "Language.SWAHILI")
        for consistency with JSON serialisation.
        """
        counts: dict[str, int] = {}
        for s in self.scripts:
            val = getattr(s, attr, "unknown")
            if isinstance(val, Enum):
                key = val.value
            else:
                key = str(val)
            counts[key] = counts.get(key, 0) + 1
        return counts
