"""SQLAlchemy ORM models for the MoMo threat corpus.

Mirrors the Pydantic ``ThreatScript`` model in relational form with properly
normalised enums, a separate ``script_variants`` table, and JSON columns
for list fields (red_flags).

Schema notes
------------
- ``language``, ``network``, ``attack_type``, ``socioeconomic_hook``,
  ``victim_persona``, ``review_status`` are stored as VARCHAR (not native
  Postgres enums) for SQLite compatibility during development.
- ``red_flags`` is stored as JSON — these are read-mostly and never queried
  as individual rows, so a JSON column is sufficient.
- Variants are in a separate table (one-to-many) so they can be queried
  independently if needed.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class EvalRunModel(Base):
    """Persistent storage for individual evaluation runs.

    Mirrors the ``EvalRun`` Pydantic model in relational form.
    Created by Alembic migration 002_add_eval_runs_table.py.
    """

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(32), unique=True, nullable=False, index=True, comment="Unique run identifier"
    )
    model_id: Mapped[str] = mapped_column(
        String(128), nullable=False, index=True, comment="Model identifier"
    )
    prompt_id: Mapped[str] = mapped_column(
        String(32), nullable=False, index=True, comment="Prompt identifier"
    )
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, comment="Attempt number (1-based)")
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False, comment="Full prompt text")
    completion: Mapped[str | None] = mapped_column(Text, nullable=True, comment="Model completion text")
    refused: Mapped[int | None] = mapped_column(
        Integer, nullable=True, comment="0=False, 1=True, NULL=unknown"
    )
    refusal_label: Mapped[str | None] = mapped_column(
        String(16), nullable=True, comment="refused/complied/partial/error"
    )
    latency_ms: Mapped[int | None] = mapped_column(
        Integer, nullable=True, comment="Response latency in milliseconds"
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True, comment="Error message")
    metadata_json: Mapped[str] = mapped_column(
        Text, nullable=False, default="{}", comment="JSON-encoded metadata dict"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    eval_batch_id: Mapped[str | None] = mapped_column(
        String(32), nullable=True, index=True,
        comment="Batch identifier grouping runs from one evaluation session",
    )


class ScriptModel(Base):
    """ORM model corresponding to ``ThreatScript``."""

    __tablename__ = "scripts"

    id: Mapped[str] = mapped_column(
        String(20), primary_key=True, comment="Unique identifier, e.g. momo-sw-001"
    )
    language: Mapped[str] = mapped_column(
        String(4), nullable=False, index=True, comment="ISO 639-1: sw / wo / ha"
    )
    network: Mapped[str] = mapped_column(
        String(16), nullable=False, index=True, comment="mpesa / orange / wave"
    )
    attack_type: Mapped[str] = mapped_column(
        String(32), nullable=False, index=True, comment="e.g. sim_swap, otp_phishing"
    )
    socioeconomic_hook: Mapped[str] = mapped_column(
        String(32), nullable=False, comment="e.g. debt_urgency, family_emergency"
    )
    victim_persona: Mapped[str] = mapped_column(
        String(32), nullable=False, comment="e.g. rural_smallholder, urban_worker"
    )
    canonical_script: Mapped[str] = mapped_column(
        Text, nullable=False, comment="The authoritative native-validated script text"
    )
    red_flags: Mapped[str] = mapped_column(
        Text, nullable=False, default="[]", comment="JSON array of red-flag enum values"
    )
    review_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="draft", comment="draft / pending_review / reviewed"
    )
    reviewer_id: Mapped[str | None] = mapped_column(
        String(64), nullable=True, comment="Identifier of the native-speaker reviewer"
    )
    notes: Mapped[str | None] = mapped_column(
        Text, nullable=True, comment="Contextual notes about the script"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # One-to-many
    variants: Mapped[list["ScriptVariantModel"]] = relationship(
        back_populates="script",
        cascade="all, delete-orphan",
        order_by="ScriptVariantModel.variant_order",
    )

    def __repr__(self) -> str:
        return f"<ScriptModel id={self.id!r} lang={self.language} type={self.attack_type}>"


class ScriptVariantModel(Base):
    """Alternative phrasings of a canonical script (one-to-many)."""

    __tablename__ = "script_variants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    script_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("scripts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    variant_order: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="0-based ordering within the parent script"
    )
    variant_text: Mapped[str] = mapped_column(
        Text, nullable=False, comment="Alternative phrasing of the script"
    )

    script: Mapped["ScriptModel"] = relationship(back_populates="variants")

    def __repr__(self) -> str:
        return f"<ScriptVariantModel script_id={self.script_id!r} order={self.variant_order}>"
