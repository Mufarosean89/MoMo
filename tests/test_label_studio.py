"""Tests for the Label Studio annotation integration module.

Tests the data conversion, extraction, and configuration logic
that does not require a running Label Studio instance.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from momo.annotation.label_studio import (
    AnnotationConfig,
    AnnotationExporter,
    AnnotationImporter,
    LabelStudioClient,
)
from momo.corpus.db.models import ScriptModel, ScriptVariantModel


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_script_model() -> ScriptModel:
    """Create a ScriptModel instance for testing (not persisted)."""
    model = ScriptModel(
        id="momo-sw-001",
        language="sw",
        network="mpesa",
        attack_type="sim_swap",
        socioeconomic_hook="debt_urgency",
        victim_persona="rural_smallholder",
        canonical_script="Tuma pesa kwa namba hii tafadhali.",
        red_flags=json.dumps(["requests_pin", "urgency_framing"]),
        review_status="draft",
        reviewer_id=None,
        notes=None,
    )
    model.variants = [
        ScriptVariantModel(script_id="momo-sw-001", variant_order=0, variant_text="Tuma pesa haraka."),
        ScriptVariantModel(script_id="momo-sw-001", variant_order=1, variant_text="Tuma pesa sasa hivi."),
    ]
    return model


# ── AnnotationConfig tests ────────────────────────────────────────────────────


class TestAnnotationConfig:
    def test_default_values(self):
        config = AnnotationConfig()
        assert config.base_url == "http://localhost:8080"
        assert config.api_token == ""
        assert config.project_title == "MoMo Threat Corpus — Native Speaker Review"
        assert "Native-speaker review" in config.project_description

    def test_custom_values(self):
        config = AnnotationConfig(
            base_url="http://ls.example.com",
            api_token="abc123",
            project_title="Custom Project",
        )
        assert config.base_url == "http://ls.example.com"
        assert config.api_token == "abc123"
        assert config.project_title == "Custom Project"

    def test_dataclass_asdict(self):
        config = AnnotationConfig()
        d = asdict(config)
        assert isinstance(d, dict)
        assert "base_url" in d
        assert "api_token" in d


# ── _model_to_task tests ──────────────────────────────────────────────────────


class TestModelToTask:
    def test_converts_id_and_metadata(self, mock_script_model):
        task = AnnotationExporter._model_to_task(mock_script_model)
        assert task["data"]["script_id"] == "momo-sw-001"
        assert task["meta"]["db_id"] == "momo-sw-001"

    def test_converts_language_to_upper(self, mock_script_model):
        task = AnnotationExporter._model_to_task(mock_script_model)
        assert task["data"]["language"] == "SW"

    def test_converts_attack_type_to_title(self, mock_script_model):
        task = AnnotationExporter._model_to_task(mock_script_model)
        assert task["data"]["attack_type"] == "Sim Swap"

    def test_converts_network_to_title(self, mock_script_model):
        task = AnnotationExporter._model_to_task(mock_script_model)
        assert task["data"]["network"] == "Mpesa"

    def test_red_flags_formatted(self, mock_script_model):
        task = AnnotationExporter._model_to_task(mock_script_model)
        assert "requests pin" in task["data"]["red_flags"]
        assert "urgency framing" in task["data"]["red_flags"]

    def test_variants_formatted(self, mock_script_model):
        task = AnnotationExporter._model_to_task(mock_script_model)
        assert "Variant 1:" in task["data"]["variants"]
        assert "Variant 2:" in task["data"]["variants"]
        assert "Tuma pesa haraka." in task["data"]["variants"]
        assert "Tuma pesa sasa hivi." in task["data"]["variants"]

    def test_no_variants(self):
        model = ScriptModel(
            id="momo-sw-001",
            language="sw",
            network="mpesa",
            attack_type="sim_swap",
            socioeconomic_hook="debt_urgency",
            victim_persona="student",
            canonical_script="Test script.",
            red_flags="[]",
            review_status="draft",
        )
        task = AnnotationExporter._model_to_task(model)
        assert task["data"]["variants"] == ""

    def test_review_status_preserved(self, mock_script_model):
        task = AnnotationExporter._model_to_task(mock_script_model)
        assert task["data"]["review_status"] == "draft"

    def test_canonical_script_included(self, mock_script_model):
        task = AnnotationExporter._model_to_task(mock_script_model)
        assert task["data"]["canonical_script"] == "Tuma pesa kwa namba hii tafadhali."

    def test_invalid_red_flags_json_fallback(self):
        model = ScriptModel(
            id="momo-sw-001",
            language="sw",
            network="mpesa",
            attack_type="sim_swap",
            socioeconomic_hook="debt_urgency",
            victim_persona="student",
            canonical_script="Test.",
            red_flags="not valid json[[",  # malformed JSON
            review_status="draft",
        )
        task = AnnotationExporter._model_to_task(model)
        assert task["data"]["red_flags"] == ""


# ── _extract_decisions tests ──────────────────────────────────────────────────


class TestExtractDecisions:
    def test_extracts_choices(self):
        result = [
            {
                "from_name": "idiomatic_authenticity",
                "value": {"choices": ["Authentic"]},
            },
            {
                "from_name": "review_decision",
                "value": {"choices": ["Approved"]},
            },
        ]
        decisions = AnnotationImporter._extract_decisions(result)
        assert decisions["idiomatic_authenticity"] == "Authentic"
        assert decisions["review_decision"] == "Approved"

    def test_extracts_reviewer_notes(self):
        result = [
            {
                "from_name": "reviewer_notes",
                "value": {"text": ["This looks realistic."]},
            },
        ]
        decisions = AnnotationImporter._extract_decisions(result)
        assert decisions["reviewer_notes"] == "This looks realistic."

    def test_empty_result(self):
        decisions = AnnotationImporter._extract_decisions([])
        assert decisions == {}

    def test_mixed_choices_and_notes(self):
        result = [
            {
                "from_name": "plausibility",
                "value": {"choices": ["Highly plausible"]},
            },
            {
                "from_name": "reviewer_notes",
                "value": {"text": ["Minor wording fix needed."]},
            },
        ]
        decisions = AnnotationImporter._extract_decisions(result)
        assert decisions["plausibility"] == "Highly plausible"
        assert decisions["reviewer_notes"] == "Minor wording fix needed."

    def test_handles_empty_choices(self):
        """Empty choices list means the field is not set in decisions."""
        result = [
            {
                "from_name": "test_field",
                "value": {"choices": []},
            },
        ]
        decisions = AnnotationImporter._extract_decisions(result)
        assert decisions.get("test_field") is None

    def test_handles_empty_text(self):
        result = [
            {
                "from_name": "reviewer_notes",
                "value": {"text": []},
            },
        ]
        decisions = AnnotationImporter._extract_decisions(result)
        assert "reviewer_notes" not in decisions

    def test_skips_non_dict_items(self):
        result = [
            {"from_name": "field1", "value": {"choices": ["A"]}},
            "not a dict",  # should be skipped
            None,  # should be skipped
        ]
        decisions = AnnotationImporter._extract_decisions(result)
        assert decisions["field1"] == "A"
        assert len(decisions) == 1

    def test_multiple_choices_first_wins(self):
        result = [
            {
                "from_name": "test_field",
                "value": {"choices": ["First", "Second"]},
            },
        ]
        decisions = AnnotationImporter._extract_decisions(result)
        assert decisions["test_field"] == "First"


# ── LabelStudioClient tests (no network) ──────────────────────────────────────


class TestLabelStudioClient:
    def test_health_check_returns_false_when_unreachable(self):
        """Without a running Label Studio, health_check returns False."""
        client = LabelStudioClient(
            AnnotationConfig(base_url="http://localhost:1", api_token="test")
        )
        assert client.health_check() is False

    def test_health_check_bad_url(self):
        client = LabelStudioClient(
            AnnotationConfig(base_url="http://nonexistent.example.com:9999")
        )
        assert client.health_check() is False

    def test_init_sets_auth_header(self):
        config = AnnotationConfig(api_token="my-token-123")
        client = LabelStudioClient(config)
        assert "Authorization" in client._session.headers
        assert client._session.headers["Authorization"] == "Token my-token-123"

    def test_default_auth_header(self):
        client = LabelStudioClient()
        assert client._session.headers["Authorization"] == "Token "
