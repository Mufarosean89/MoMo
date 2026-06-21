"""Initial corpus schema: scripts + script_variants tables.

Revision ID: 001
Revises: None
Create Date: 2026-05-29
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ── scripts table ───────────────────────────────────────────────────────
    op.create_table(
        "scripts",
        sa.Column("id", sa.String(20), primary_key=True, comment="Unique identifier, e.g. momo-sw-001"),
        sa.Column("language", sa.String(4), nullable=False, index=True, comment="ISO 639-1: sw / wo / ha"),
        sa.Column("network", sa.String(16), nullable=False, index=True, comment="mpesa / orange / wave"),
        sa.Column("attack_type", sa.String(32), nullable=False, index=True, comment="e.g. sim_swap, otp_phishing"),
        sa.Column("socioeconomic_hook", sa.String(32), nullable=False, comment="e.g. debt_urgency"),
        sa.Column("victim_persona", sa.String(32), nullable=False, comment="e.g. rural_smallholder"),
        sa.Column("canonical_script", sa.Text, nullable=False, comment="Authoritative script text"),
        sa.Column("red_flags", sa.Text, nullable=False, server_default="[]", comment="JSON array of red-flag values"),
        sa.Column("review_status", sa.String(20), nullable=False, server_default="draft", comment="draft/pending_review/reviewed"),
        sa.Column("reviewer_id", sa.String(64), nullable=True, comment="Native-speaker reviewer identifier"),
        sa.Column("notes", sa.Text, nullable=True, comment="Contextual notes"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    # ── script_variants table ───────────────────────────────────────────────
    op.create_table(
        "script_variants",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("script_id", sa.String(20), sa.ForeignKey("scripts.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("variant_order", sa.Integer, nullable=False, comment="0-based ordering"),
        sa.Column("variant_text", sa.Text, nullable=False, comment="Alternative phrasing"),
    )


def downgrade() -> None:
    op.drop_table("script_variants")
    op.drop_table("scripts")
