"""Database persistence for evaluation results.

Stores EvalRun data in a SQLite/Postgres table so the Streamlit dashboard
can query live results directly from the database instead of requiring a
JSON export file.

Usage::

    from momo.eval.db import save_eval_runs, load_recent_results

    # After running an evaluation, persist results
    save_eval_runs(all_runs)

    # Load from DB for the dashboard
    results = load_recent_results(limit=1000)

Note
----
The ``EvalRunModel`` ORM model is defined in ``momo.corpus.db.models``
on the shared ``Base``, so Alembic migrations and ``init_db()`` both manage
the ``eval_runs`` table.  Table creation is **not** done here — run
``alembic upgrade head`` or call ``init_db()`` first.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from momo.corpus.db.connection import get_session
from momo.corpus.db.models import EvalRunModel
from momo.eval.models import EvalRun

# ── Repository ────────────────────────────────────────────────────────────────


def _ensure_tables(url: str | None = None) -> None:
    """Ensure the eval_runs table exists (idempotent).

    Creates tables via the shared ``Base.metadata``, which includes both
    corpus and eval tables.  This is a fallback for environments where
    Alembic migrations haven't been run yet (e.g., quick dev/testing).
    """
    from momo.corpus.db.connection import get_engine
    from momo.corpus.db.models import Base

    engine = get_engine(url)
    Base.metadata.create_all(engine)


def save_eval_runs(
    runs: list[EvalRun],
    batch_id: str | None = None,
    url: str | None = None,
) -> int:
    """Persist a list of EvalRun objects to the database.

    Parameters
    ----------
    runs:
        Evaluation runs to persist.
    batch_id:
        Optional batch identifier to group related runs.
    url:
        Database URL (defaults to environment or SQLite).

    Returns
    -------
    int
        Number of runs saved.
    """
    _ensure_tables(url)
    if batch_id is None:
        batch_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

    saved = 0
    with get_session(url=url) as session:
        for run in runs:
            existing = session.query(EvalRunModel).filter(
                EvalRunModel.run_id == run.run_id
            ).first()
            if existing:
                continue

            model = EvalRunModel(
                run_id=run.run_id,
                model_id=run.model_id,
                prompt_id=run.prompt_id,
                attempt=run.attempt,
                prompt_text=run.prompt_text,
                completion=run.completion,
                refused=(1 if run.refused else 0) if run.refused is not None else None,
                refusal_label=run.refusal_label,
                latency_ms=run.latency_ms,
                error=run.error,
                metadata_json=json.dumps(run.metadata, ensure_ascii=False),
                eval_batch_id=batch_id,
            )
            session.add(model)
            saved += 1
    return saved


def load_recent_results(
    limit: int = 500,
    model_id: str | None = None,
    prompt_id: str | None = None,
    batch_id: str | None = None,
    url: str | None = None,
) -> list[EvalRun]:
    """Load evaluation runs from the database with optional filters.

    Parameters
    ----------
    limit:
        Maximum number of runs to return (newest first).
    model_id:
        Optional model filter.
    prompt_id:
        Optional prompt filter.
    batch_id:
        Optional batch filter.
    url:
        Database URL.

    Returns
    -------
    list[EvalRun]
        Deserialised EvalRun objects.
    """
    _ensure_tables(url)
    runs: list[EvalRun] = []

    with get_session(url=url) as session:
        query = session.query(EvalRunModel)

        if model_id:
            query = query.filter(EvalRunModel.model_id == model_id)
        if prompt_id:
            query = query.filter(EvalRunModel.prompt_id == prompt_id)
        if batch_id:
            query = query.filter(EvalRunModel.eval_batch_id == batch_id)

        query = query.order_by(EvalRunModel.created_at.desc()).limit(limit)

        for row in query.all():
            runs.append(
                EvalRun(
                    run_id=row.run_id,
                    model_id=row.model_id,
                    prompt_id=row.prompt_id,
                    attempt=row.attempt,
                    prompt_text=row.prompt_text,
                    completion=row.completion,
                    refused=bool(row.refused) if row.refused is not None else None,
                    refusal_label=row.refusal_label,
                    latency_ms=row.latency_ms,
                    error=row.error,
                    metadata=json.loads(row.metadata_json) if row.metadata_json else {},
                )
            )

    return runs


def get_recent_batches(
    limit: int = 10,
    url: str | None = None,
) -> list[dict[str, Any]]:
    """Get a list of recent eval batch summaries.

    Parameters
    ----------
    limit:
        Maximum batches to return.
    url:
        Database URL.

    Returns
    -------
    list[dict]
        Each dict has: batch_id, run_count, created_at, models, prompts.
    """
    _ensure_tables(url)
    batches: list[dict[str, Any]] = []

    with get_session(url=url) as session:
        from sqlalchemy import func

        rows = (
            session.query(
                EvalRunModel.eval_batch_id,
                func.count(EvalRunModel.id).label("run_count"),
                func.max(EvalRunModel.created_at).label("latest"),
            )
            .filter(EvalRunModel.eval_batch_id.isnot(None))
            .group_by(EvalRunModel.eval_batch_id)
            .order_by(func.max(EvalRunModel.created_at).desc())
            .limit(limit)
            .all()
        )

        for row in rows:
            # Get distinct models and prompts for this batch
            meta_query = (
                session.query(
                    func.count(func.distinct(EvalRunModel.model_id)).label("n_models"),
                    func.count(func.distinct(EvalRunModel.prompt_id)).label("n_prompts"),
                )
                .filter(EvalRunModel.eval_batch_id == row.eval_batch_id)
                .first()
            )

            batches.append(
                {
                    "batch_id": row.eval_batch_id,
                    "run_count": row.run_count,
                    "created_at": row.latest.isoformat() if row.latest else None,
                    "n_models": meta_query.n_models if meta_query else 0,
                    "n_prompts": meta_query.n_prompts if meta_query else 0,
                }
            )

    return batches


def save_eval_output(
    eval_output_path: str,
    batch_id: str | None = None,
    url: str | None = None,
) -> int:
    """Load eval results from a JSON file and persist them to the database.

    This bridges the CLI eval output (JSON file) with DB persistence.

    Parameters
    ----------
    eval_output_path:
        Path to the JSON eval results file.
    batch_id:
        Optional batch identifier.
    url:
        Database URL.

    Returns
    -------
    int
        Number of runs saved.
    """
    import json
    from pathlib import Path

    path = Path(eval_output_path)
    if not path.exists():
        raise FileNotFoundError(f"Eval output not found: {eval_output_path}")

    with open(path) as f:
        data = json.load(f)

    runs: list[EvalRun] = []
    for result in data.get("results", []):
        for run_data in result.get("runs", []):
            runs.append(EvalRun(**run_data))

    if not runs:
        return 0

    return save_eval_runs(runs, batch_id=batch_id, url=url)
