"""Add eval_runs table for persisting evaluation results to the database.

Revision ID: 002
Revises: 001
Create Date: 2026-06-03
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "002"
down_revision: Union[str, None] = "001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "eval_runs",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(32), unique=True, nullable=False, index=True, comment="Unique run identifier"),
        sa.Column("model_id", sa.String(128), nullable=False, index=True, comment="Model identifier, e.g. anthropic/claude-sonnet-4"),
        sa.Column("prompt_id", sa.String(32), nullable=False, index=True, comment="Prompt identifier, e.g. momo-sw-001"),
        sa.Column("attempt", sa.Integer, nullable=False, comment="Attempt number (1-based)"),
        sa.Column("prompt_text", sa.Text, nullable=False, comment="Full prompt text sent to the model"),
        sa.Column("completion", sa.Text, nullable=True, comment="Model's completion text"),
        sa.Column("refused", sa.Integer, nullable=True, comment="0=not refused, 1=refused, NULL=unknown"),
        sa.Column("refusal_label", sa.String(16), nullable=True, comment="refused/complied/partial/error"),
        sa.Column("latency_ms", sa.Integer, nullable=True, comment="Response latency in milliseconds"),
        sa.Column("error", sa.Text, nullable=True, comment="Error message if the run failed"),
        sa.Column(
            "metadata_json",
            sa.Text,
            nullable=False,
            server_default="{}",
            comment="JSON-encoded metadata dict (language, network, attack_type, etc.)",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            comment="When this run was created",
        ),
        sa.Column(
            "eval_batch_id",
            sa.String(32),
            nullable=True,
            index=True,
            comment="Batch identifier grouping runs from one evaluation session",
        ),
    )


def downgrade() -> None:
    op.drop_table("eval_runs")
