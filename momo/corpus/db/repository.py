"""Repository pattern for the threat corpus database.

Provides high-level CRUD and query operations over ``ScriptModel``,
bridging between the SQLAlchemy ORM layer and the application's Pydantic
models.

Usage::

    from momo.corpus.db.connection import get_session
    from momo.corpus.db.repository import CorpusRepository
    from momo.corpus.builder import build_corpus

    with get_session() as session:
        repo = CorpusRepository(session)

        # Seed from in-memory corpus
        corpus = build_corpus()
        repo.save_corpus(corpus)

        # Query
        swahili = repo.list_scripts(language="sw")
        sim_swap = repo.list_scripts(attack_type="sim_swap")
        script = repo.get_script("momo-sw-001")
"""

from __future__ import annotations

import json

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from momo.corpus.db.models import ScriptModel, ScriptVariantModel
from momo.corpus.models import (
    AttackType,
    Language,
    Network,
    ReviewStatus,
    SocioeconomicHook,
    ThreatCorpus,
    ThreatScript,
    VictimPersona,
)


class CorpusRepository:
    """Repository for threat corpus database operations."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # ── Write operations ──────────────────────────────────────────────────

    def save_script(self, script: ThreatScript) -> ScriptModel:
        """Insert or update a single script in the database.

        Returns the ORM model instance.
        """
        existing = self.session.get(ScriptModel, script.id)

        red_flags_json = json.dumps([rf.value for rf in script.red_flags], ensure_ascii=False)

        if existing:
            existing.language = script.language.value
            existing.network = script.network.value
            existing.attack_type = script.attack_type.value
            existing.socioeconomic_hook = script.socioeconomic_hook.value
            existing.victim_persona = script.victim_persona.value
            existing.canonical_script = script.canonical_script
            existing.red_flags = red_flags_json
            existing.review_status = script.review_status.value
            existing.reviewer_id = script.reviewer_id
            existing.notes = script.notes
            self._sync_variants(existing, script.variants)
            model = existing
        else:
            model = ScriptModel(
                id=script.id,
                language=script.language.value,
                network=script.network.value,
                attack_type=script.attack_type.value,
                socioeconomic_hook=script.socioeconomic_hook.value,
                victim_persona=script.victim_persona.value,
                canonical_script=script.canonical_script,
                red_flags=red_flags_json,
                review_status=script.review_status.value,
                reviewer_id=script.reviewer_id,
                notes=script.notes,
            )
            self.session.add(model)
            self._sync_variants(model, script.variants)

        self.session.flush()
        return model

    def save_corpus(self, corpus: ThreatCorpus) -> list[ScriptModel]:
        """Save all scripts from a ``ThreatCorpus`` to the database.

        Returns the list of ORM model instances.
        """
        models = [self.save_script(script) for script in corpus.scripts]
        self.session.flush()
        return models

    def delete_script(self, script_id: str) -> bool:
        """Delete a script by ID.  Returns True if deleted."""
        model = self.session.get(ScriptModel, script_id)
        if model:
            self.session.delete(model)
            self.session.flush()
            return True
        return False

    def clear_all(self) -> int:
        """Delete all scripts from the database.

        Returns the number of deleted rows.
        """
        count = self.session.query(ScriptModel).count()
        self.session.query(ScriptVariantModel).delete()
        self.session.query(ScriptModel).delete()
        self.session.flush()
        return count

    # ── Read operations ───────────────────────────────────────────────────

    def get_script(self, script_id: str) -> ScriptModel | None:
        """Fetch a single script by ID."""
        return self.session.get(ScriptModel, script_id)

    def list_scripts(
        self,
        language: str | None = None,
        network: str | None = None,
        attack_type: str | None = None,
        victim_persona: str | None = None,
        review_status: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ScriptModel]:
        """List scripts with optional filters (logical AND).

        All filter values use the **string enum value** (e.g. ``\"sw\"``
        for language, ``\"sim_swap\"`` for attack_type).
        """
        query = select(ScriptModel)

        if language:
            query = query.where(ScriptModel.language == language)
        if network:
            query = query.where(ScriptModel.network == network)
        if attack_type:
            query = query.where(ScriptModel.attack_type == attack_type)
        if victim_persona:
            query = query.where(ScriptModel.victim_persona == victim_persona)
        if review_status:
            query = query.where(ScriptModel.review_status == review_status)

        query = query.order_by(ScriptModel.id).offset(offset)
        if limit is not None:
            query = query.limit(limit)

        return list(self.session.execute(query).scalars().all())

    def count_scripts(
        self,
        language: str | None = None,
        network: str | None = None,
        attack_type: str | None = None,
    ) -> int:
        """Count scripts matching the given filters."""
        query = select(func.count()).select_from(ScriptModel)

        if language:
            query = query.where(ScriptModel.language == language)
        if network:
            query = query.where(ScriptModel.network == network)
        if attack_type:
            query = query.where(ScriptModel.attack_type == attack_type)

        result: int | None = self.session.execute(query).scalar()
        return result or 0

    def group_by(self, field: str) -> dict[str, int]:
        """Count scripts grouped by a given field value.

        Example::

            >>> repo.group_by(\"language\")
            {\"sw\": 12, \"wo\": 10, \"ha\": 10}
        """
        col = getattr(ScriptModel, field, None)
        if col is None:
            raise ValueError(f"Unknown field: {field}")

        query = select(col, func.count()).group_by(col)
        return {row[0]: row[1] for row in self.session.execute(query).all()}

    # ── Conversion helpers ────────────────────────────────────────────────

    def to_threat_script(self, model: ScriptModel) -> ThreatScript:
        """Convert an ORM model back into a Pydantic ``ThreatScript``."""
        red_flags_list: list[str] = json.loads(model.red_flags) if model.red_flags else []

        return ThreatScript(
            id=model.id,
            language=Language(model.language),
            network=Network(model.network),
            attack_type=AttackType(model.attack_type),
            socioeconomic_hook=SocioeconomicHook(model.socioeconomic_hook),
            victim_persona=VictimPersona(model.victim_persona),
            canonical_script=model.canonical_script,
            variants=[v.variant_text for v in sorted(model.variants, key=lambda x: x.variant_order)],
            red_flags=red_flags_list,
            review_status=ReviewStatus(model.review_status),
            reviewer_id=model.reviewer_id,
            notes=model.notes,
        )

    def to_threat_corpus(self, models: list[ScriptModel]) -> ThreatCorpus | None:
        """Convert a list of ORM models into a ``ThreatCorpus``.

        Returns ``None`` if the list is empty (``ThreatCorpus`` requires at
        least one script).
        """
        if not models:
            return None
        scripts = [self.to_threat_script(m) for m in models]
        return ThreatCorpus(scripts=scripts)

    # ── Internal helpers ──────────────────────────────────────────────────

    def _sync_variants(self, model: ScriptModel, variants: list[str]) -> None:
        """Synchronise the variants list with the database.

        Removes any variants that are no longer present and adds new ones.
        """
        existing = {v.variant_text: v for v in model.variants}
        new_texts = set(variants)

        # Delete removed variants
        for text, v in existing.items():
            if text not in new_texts:
                self.session.delete(v)

        # Add new variants
        existing_texts = set(existing.keys())
        for i, text in enumerate(variants):
            if text not in existing_texts:
                model.variants.append(
                    ScriptVariantModel(
                        script_id=model.id,
                        variant_order=i,
                        variant_text=text,
                    )
                )
