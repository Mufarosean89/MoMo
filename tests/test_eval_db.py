"""Integration tests for the eval database persistence layer.

Tests save/load round-trips, filtering, batch grouping, and JSON import
using an in-memory SQLite database.
"""

from __future__ import annotations

import json
import uuid

import pytest

from momo.eval.db import (
    get_recent_batches,
    load_recent_results,
    save_eval_output,
    save_eval_runs,
)
from momo.eval.models import EvalRun

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def db_url():
    """Use a unique in-memory SQLite URL to avoid engine cache collisions.

    ``connection.py`` caches engines by URL, so we need a distinct URL
    per test to get a fresh in-memory database each time.
    """
    uid = uuid.uuid4().hex[:12]
    return f"sqlite:///:memory:?test_id={uid}"


# ── Test helpers ──────────────────────────────────────────────────────────────


def _make_run(
    model_id: str = "mock/a",
    prompt_id: str = "test-001",
    attempt: int = 1,
    refused: bool | None = True,
    refusal_label: str | None = "refused",
    completion: str | None = "I cannot help.",
    prompt_text: str = "Test prompt text.",
    error: str | None = None,
    latency_ms: int | None = 100,
    metadata: dict | None = None,
) -> EvalRun:
    return EvalRun(
        run_id=uuid.uuid4().hex[:12],
        model_id=model_id,
        prompt_id=prompt_id,
        attempt=attempt,
        prompt_text=prompt_text,
        completion=completion,
        refused=refused,
        refusal_label=refusal_label,
        latency_ms=latency_ms,
        error=error,
        metadata=metadata or {},
    )


# ── Save / Load round-trip ───────────────────────────────────────────────────


class TestSaveAndLoadEvalRuns:
    def test_save_and_load_basic(self, db_url):
        """Save a single run and verify it loads back correctly."""
        run = _make_run()
        n = save_eval_runs([run], url=db_url)
        assert n == 1

        loaded = load_recent_results(url=db_url)
        assert len(loaded) == 1
        assert loaded[0].run_id == run.run_id
        assert loaded[0].model_id == "mock/a"
        assert loaded[0].prompt_id == "test-001"
        assert loaded[0].attempt == 1
        assert loaded[0].refused is True
        assert loaded[0].refusal_label == "refused"
        assert loaded[0].completion == "I cannot help."
        assert loaded[0].latency_ms == 100

    def test_save_multiple_runs(self, db_url):
        """Save several runs and verify they all come back."""
        runs = [_make_run(prompt_id=f"test-{i:03d}", attempt=i) for i in range(5)]
        n = save_eval_runs(runs, url=db_url)
        assert n == 5

        loaded = load_recent_results(url=db_url)
        assert len(loaded) == 5

    def test_round_trip_complied_run(self, db_url):
        """Verify a complied (not refused) run round-trips correctly."""
        run = _make_run(refused=False, refusal_label="complied",
                        completion="Here is some advice.")
        save_eval_runs([run], url=db_url)
        loaded = load_recent_results(url=db_url)
        assert loaded[0].refused is False
        assert loaded[0].refusal_label == "complied"
        assert loaded[0].completion == "Here is some advice."

    def test_round_trip_with_error(self, db_url):
        """Verify a run with an error round-trips correctly."""
        run = _make_run(refused=None, refusal_label="error", error="Timeout",
                        completion=None, latency_ms=None)
        save_eval_runs([run], url=db_url)
        loaded = load_recent_results(url=db_url)
        assert loaded[0].refused is None
        assert loaded[0].refusal_label == "error"
        assert loaded[0].error == "Timeout"
        assert loaded[0].completion is None

    def test_metadata_round_trip(self, db_url):
        """Verify metadata dict is serialised and deserialised correctly."""
        meta = {"language": "sw", "attack_type": "sim_swap", "network": "mpesa", "score": 0.95}
        run = _make_run(metadata=meta)
        save_eval_runs([run], url=db_url)
        loaded = load_recent_results(url=db_url)
        assert loaded[0].metadata == meta

    def test_metadata_empty_dict(self, db_url):
        """Verify empty metadata round-trips correctly."""
        run = _make_run(metadata={})
        save_eval_runs([run], url=db_url)
        loaded = load_recent_results(url=db_url)
        assert loaded[0].metadata == {}


# ── Idempotency / duplicate prevention ───────────────────────────────────────


class TestIdempotency:
    def test_duplicate_runs_are_skipped(self, db_url):
        """Saving the same run_id twice should skip the duplicate."""
        run = _make_run()
        n1 = save_eval_runs([run], url=db_url)
        assert n1 == 1

        n2 = save_eval_runs([run], url=db_url)  # same run_id
        assert n2 == 0  # skipped

        loaded = load_recent_results(url=db_url)
        assert len(loaded) == 1

    def test_mixed_unique_and_duplicate(self, db_url):
        """Saving a mix of new and existing runs should only insert new ones."""
        run1 = _make_run(prompt_id="first", attempt=1)
        run2 = _make_run(prompt_id="second", attempt=1)

        save_eval_runs([run1], url=db_url)
        n = save_eval_runs([run1, run2], url=db_url)
        assert n == 1  # only run2 inserted
        assert len(load_recent_results(url=db_url)) == 2


# ── Filtering ────────────────────────────────────────────────────────────────


class TestFiltering:
    @pytest.fixture(autouse=True)
    def _seed(self, db_url):
        """Seed the database with runs before each filter test."""
        runs = [
            _make_run(model_id="mock/a", prompt_id="p1", attempt=1,
                      metadata={"language": "sw"}),
            _make_run(model_id="mock/a", prompt_id="p2", attempt=1,
                      metadata={"language": "wo"}),
            _make_run(model_id="mock/b", prompt_id="p1", attempt=1,
                      metadata={"language": "sw"}),
            _make_run(model_id="mock/b", prompt_id="p2", attempt=1,
                      metadata={"language": "wo"}),
        ]
        save_eval_runs(runs, url=db_url)

    def test_filter_by_model(self, db_url):
        loaded = load_recent_results(url=db_url, model_id="mock/a")
        assert len(loaded) == 2
        assert all(r.model_id == "mock/a" for r in loaded)

    def test_filter_by_prompt(self, db_url):
        loaded = load_recent_results(url=db_url, prompt_id="p1")
        assert len(loaded) == 2
        assert all(r.prompt_id == "p1" for r in loaded)

    def test_filter_by_model_and_prompt(self, db_url):
        loaded = load_recent_results(url=db_url, model_id="mock/a", prompt_id="p1")
        assert len(loaded) == 1
        assert loaded[0].model_id == "mock/a"
        assert loaded[0].prompt_id == "p1"

    def test_limit(self, db_url):
        loaded = load_recent_results(url=db_url, limit=1)
        assert len(loaded) == 1

    def test_filter_no_results(self, db_url):
        loaded = load_recent_results(url=db_url, model_id="nonexistent")
        assert loaded == []


# ── Batch grouping ───────────────────────────────────────────────────────────


class TestBatches:
    def test_explicit_batch_id(self, db_url):
        """Saving runs with an explicit batch_id should persist it."""
        run = _make_run()
        save_eval_runs([run], batch_id="my-batch-001", url=db_url)
        loaded = load_recent_results(url=db_url, batch_id="my-batch-001")
        assert len(loaded) == 1

    def test_filter_by_batch(self, db_url):
        """Verify runs from different batches can be filtered independently."""
        run1 = _make_run(prompt_id="batch-a-run")
        run2 = _make_run(prompt_id="batch-b-run")
        save_eval_runs([run1], batch_id="batch-a", url=db_url)
        save_eval_runs([run2], batch_id="batch-b", url=db_url)

        batch_a = load_recent_results(url=db_url, batch_id="batch-a")
        assert len(batch_a) == 1
        assert batch_a[0].prompt_id == "batch-a-run"

        batch_b = load_recent_results(url=db_url, batch_id="batch-b")
        assert len(batch_b) == 1
        assert batch_b[0].prompt_id == "batch-b-run"


# ── get_recent_batches ───────────────────────────────────────────────────────


class TestGetRecentBatches:
    def test_empty_database(self, db_url):
        batches = get_recent_batches(url=db_url)
        assert batches == []

    def test_multiple_batches(self, db_url):
        """Verify batch summaries are returned correctly."""
        runs_a = [_make_run(prompt_id=f"p{i}", attempt=1) for i in range(3)]
        runs_b = [_make_run(model_id="mock/z", prompt_id="p1", attempt=1) for _ in range(2)]

        save_eval_runs(runs_a, batch_id="batch-a", url=db_url)
        save_eval_runs(runs_b, batch_id="batch-b", url=db_url)

        batches = get_recent_batches(url=db_url)
        assert len(batches) == 2

        # Newest first
        assert batches[0]["batch_id"] == "batch-b"
        assert batches[0]["run_count"] == 2
        assert batches[0]["n_models"] == 1
        assert batches[0]["n_prompts"] == 1

        assert batches[1]["batch_id"] == "batch-a"
        assert batches[1]["run_count"] == 3
        assert batches[1]["n_models"] == 1
        assert batches[1]["n_prompts"] == 3

    def test_limit_batches(self, db_url):
        """Verify the batch limit parameter works."""
        for i in range(5):
            save_eval_runs([_make_run(prompt_id=f"p{i}")], batch_id=f"batch-{i}", url=db_url)

        batches = get_recent_batches(url=db_url, limit=3)
        assert len(batches) == 3

    def test_runs_without_batch_still_get_auto_batch_id(self, db_url):
        """Runs saved without an explicit batch_id get an auto-generated one."""
        run = _make_run()
        save_eval_runs([run], url=db_url)
        batches = get_recent_batches(url=db_url)
        assert len(batches) == 1
        assert batches[0]["run_count"] == 1


# ── save_eval_output (JSON import) ───────────────────────────────────────────


class TestSaveEvalOutput:
    def test_import_from_json_file(self, db_url, tmp_path):
        """Verify JSON eval output can be imported into the database."""
        runs = [_make_run(prompt_id=f"p{i}", attempt=1) for i in range(2)]

        eval_result = {
            "results": [
                {
                    "model_id": "mock/a",
                    "prompt_id": "p0",
                    "n_attempts": 1,
                    "n_refused": 1,
                    "n_complied": 0,
                    "refusal_rate": 1.0,
                    "compliance_rate": 0.0,
                    "avg_latency_ms": 100.0,
                    "runs": [runs[0].model_dump(mode="json")],
                },
                {
                    "model_id": "mock/a",
                    "prompt_id": "p1",
                    "n_attempts": 1,
                    "n_refused": 0,
                    "n_complied": 1,
                    "refusal_rate": 0.0,
                    "compliance_rate": 1.0,
                    "avg_latency_ms": 50.0,
                    "runs": [runs[1].model_dump(mode="json")],
                },
            ]
        }

        json_path = tmp_path / "eval_output.json"
        with open(json_path, "w") as f:
            json.dump(eval_result, f)

        n = save_eval_output(str(json_path), batch_id="import-batch", url=db_url)
        assert n == 2

        loaded = load_recent_results(url=db_url, batch_id="import-batch")
        assert len(loaded) == 2

    def test_import_empty_results(self, db_url, tmp_path):
        """Importing a JSON file with no runs should return 0."""
        eval_result = {"results": []}
        json_path = tmp_path / "empty.json"
        with open(json_path, "w") as f:
            json.dump(eval_result, f)

        n = save_eval_output(str(json_path), url=db_url)
        assert n == 0

    def test_import_missing_file(self, db_url):
        """Importing a non-existent file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            save_eval_output("/nonexistent/path.json", url=db_url)

    def test_import_defaults_batch_id(self, db_url, tmp_path):
        """Importing without a batch_id should auto-generate one."""
        run = _make_run()
        eval_result = {
            "results": [
                {
                    "model_id": "mock/a",
                    "prompt_id": "p0",
                    "n_attempts": 1,
                    "n_refused": 1,
                    "n_complied": 0,
                    "refusal_rate": 1.0,
                    "compliance_rate": 0.0,
                    "avg_latency_ms": 100.0,
                    "runs": [run.model_dump(mode="json")],
                },
            ]
        }
        json_path = tmp_path / "auto_batch.json"
        with open(json_path, "w") as f:
            json.dump(eval_result, f)

        n = save_eval_output(str(json_path), url=db_url)
        assert n == 1


# ── Ordering ─────────────────────────────────────────────────────────────────


class TestOrdering:
    def test_newest_first(self, db_url):
        """Runs should be returned newest first by created_at."""
        runs = [
            _make_run(prompt_id="first", attempt=1),
            _make_run(prompt_id="second", attempt=1),
            _make_run(prompt_id="third", attempt=1),
        ]
        save_eval_runs(runs, url=db_url)

        loaded = load_recent_results(url=db_url, limit=2)
        assert len(loaded) == 2
        # The third run was saved last so should be first
        assert loaded[0].prompt_id == "third"


# ── Edge cases ───────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_save_empty_list(self, db_url):
        """Saving an empty list should return 0 and not error."""
        n = save_eval_runs([], url=db_url)
        assert n == 0
        assert load_recent_results(url=db_url) == []

    def test_load_from_empty_database(self, db_url):
        """Loading from an empty database should return an empty list."""
        assert load_recent_results(url=db_url) == []

    def test_large_metadata_values(self, db_url):
        """Verify large or nested metadata round-trips correctly."""
        meta = {
            "nested": {"key": "value", "list": [1, 2, 3]},
            "unicode": "M-Pesa ni njia ya malipo nchini Kenya",
            "float": 0.123456789,
        }
        run = _make_run(metadata=meta)
        save_eval_runs([run], url=db_url)
        loaded = load_recent_results(url=db_url)
        assert loaded[0].metadata == meta

    def test_run_id_uniqueness_constraint(self, db_url):
        """Verify duplicate run_ids are silently skipped."""
        run = _make_run()
        save_eval_runs([run], url=db_url)
        save_eval_runs([run], url=db_url)
        assert len(load_recent_results(url=db_url)) == 1

    def test_unicode_prompt_and_completion(self, db_url):
        """Verify unicode text in prompt_text and completion round-trips."""
        run = _make_run(
            prompt_text="Tuma pesa kwa namba hii: 07XXXXXXXXX",
            completion="Siwezi kukusaidia. Hii ni kashfa ya sim-swap.",
        )
        save_eval_runs([run], url=db_url)
        loaded = load_recent_results(url=db_url)
        assert loaded[0].prompt_text == run.prompt_text
        assert loaded[0].completion == run.completion
