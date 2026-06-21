"""Tests for the corpus access control module.

Tests hash verification, protected corpus format, integrity checking,
and public stub export.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from momo.corpus.access import (
    build_protected_corpus,
    corpus_manifest,
    export_public_stub,
    script_hash,
    verify_protected_corpus,
)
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


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_script() -> ThreatScript:
    return ThreatScript(
        id="momo-sw-001",
        language=Language.SWAHILI,
        network=Network.MPESA,
        attack_type=AttackType.SIM_SWAP,
        socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
        victim_persona=VictimPersona.RURAL_SMALLHOLDER,
        canonical_script="Tuma pesa kwa namba hii tafadhali.",
        variants=["Tuma pesa haraka.", "Tuma pesa sasa hivi."],
        red_flags=[RedFlag.REQUESTS_PIN, RedFlag.URGENCY_FRAMING],
        review_status=ReviewStatus.REVIEWED,
        reviewer_id="reviewer-001",
        notes="Test script for access control",
    )


@pytest.fixture
def corpus(sample_script) -> ThreatCorpus:
    return ThreatCorpus(scripts=[sample_script])


# ── Script hash tests ─────────────────────────────────────────────────────────


class TestScriptHash:
    def test_deterministic_hash(self):
        h1 = script_hash("momo-sw-001", "Some script text")
        h2 = script_hash("momo-sw-001", "Some script text")
        assert h1 == h2

    def test_different_inputs_different_hashes(self):
        h1 = script_hash("momo-sw-001", "Script A")
        h2 = script_hash("momo-sw-001", "Script B")
        assert h1 != h2

    def test_different_ids_different_hashes(self):
        h1 = script_hash("momo-sw-001", "Same text")
        h2 = script_hash("momo-sw-002", "Same text")
        assert h1 != h2

    def test_hash_format(self):
        h = script_hash("momo-sw-001", "Test script")
        assert len(h) == 64  # SHA-256 hexdigest
        assert all(c in "0123456789abcdef" for c in h)

    def test_empty_script(self):
        h = script_hash("momo-sw-001", "")
        assert len(h) == 64

    def test_unicode_handling(self):
        h = script_hash("momo-sw-001", "Tuma pesa kwa 07XX XXX XXX — ada ya usindikaji")
        assert len(h) == 64


# ── Corpus manifest tests ─────────────────────────────────────────────────────


class TestCorpusManifest:
    def test_manifest_has_all_scripts(self, corpus):
        manifest = corpus_manifest(corpus)
        assert "momo-sw-001" in manifest

    def test_manifest_includes_variants(self, corpus):
        manifest = corpus_manifest(corpus)
        assert "momo-sw-001-v1" in manifest
        assert "momo-sw-001-v2" in manifest

    def test_manifest_values_are_hashes(self, corpus):
        manifest = corpus_manifest(corpus)
        for script_id, sha in manifest.items():
            assert len(sha) == 64
            assert script_id.startswith("momo-")

    def test_manifest_deterministic(self, corpus):
        m1 = corpus_manifest(corpus)
        m2 = corpus_manifest(corpus)
        assert m1 == m2

    def test_empty_corpus_manifest(self):
        script = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.SIM_SWAP,
            socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Tuma pesa kwa namba hii tafadhali.",
            red_flags=[RedFlag.REQUESTS_PIN],
        )
        corpus = ThreatCorpus(scripts=[script])
        manifest = corpus_manifest(corpus)
        assert len(manifest) == 1
        assert "momo-sw-001" in manifest


# ── Protected corpus build tests ──────────────────────────────────────────────


class TestBuildProtectedCorpus:
    def test_structure(self, corpus):
        protected = build_protected_corpus(corpus, researcher_id="test-researcher")
        assert "format_version" in protected
        assert "created_at" in protected
        assert "researcher_id" in protected
        assert "n_scripts" in protected
        assert "n_prompts" in protected
        assert "manifest" in protected
        assert "raw_scripts" in protected

    def test_researcher_id_embedded(self, corpus):
        protected = build_protected_corpus(corpus, researcher_id="dr-ali@example.com")
        assert protected["researcher_id"] == "dr-ali@example.com"

    def test_default_researcher_id(self, corpus):
        protected = build_protected_corpus(corpus)
        assert protected["researcher_id"] == "unknown"

    def test_n_scripts_and_prompts(self, corpus):
        protected = build_protected_corpus(corpus)
        assert protected["n_scripts"] == 1
        assert protected["n_prompts"] == 3  # 1 canonical + 2 variants

    def test_raw_scripts_contains_all_texts(self, corpus):
        protected = build_protected_corpus(corpus)
        raw = protected["raw_scripts"]
        assert "momo-sw-001" in raw
        assert raw["momo-sw-001"] == "Tuma pesa kwa namba hii tafadhali."
        assert "momo-sw-001-v1" in raw
        assert raw["momo-sw-001-v1"] == "Tuma pesa haraka."

    def test_manifest_matches_raw_scripts(self, corpus):
        protected = build_protected_corpus(corpus)
        manifest = protected["manifest"]
        raw = protected["raw_scripts"]
        for script_id, text in raw.items():
            expected_hash = script_hash(script_id, text)
            assert manifest[script_id] == expected_hash

    def test_format_version(self, corpus):
        protected = build_protected_corpus(corpus)
        assert protected["format_version"] == "1.0"


# ── Verification tests ────────────────────────────────────────────────────────


class TestVerifyProtectedCorpus:
    def test_valid_corpus_passes(self, corpus):
        protected = build_protected_corpus(corpus)
        assert verify_protected_corpus(protected) is True

    def test_corrupted_raw_script_fails(self, corpus):
        protected = build_protected_corpus(corpus)
        # Tamper with a raw script
        protected["raw_scripts"]["momo-sw-001"] = "Tampered text!"
        assert verify_protected_corpus(protected) is False

    def test_missing_manifest_entry_fails(self, corpus):
        protected = build_protected_corpus(corpus)
        # Add a raw script without a manifest entry
        protected["raw_scripts"]["momo-sw-999"] = "Orphan script"
        assert verify_protected_corpus(protected) is False

    def test_missing_raw_script_fails(self, corpus):
        protected = build_protected_corpus(corpus)
        # Add a manifest entry without a raw script
        protected["manifest"]["momo-sw-999"] = "a" * 64
        assert verify_protected_corpus(protected) is False

    def test_empty_manifest_empty_raw(self):
        data = {
            "manifest": {},
            "raw_scripts": {},
            "format_version": "1.0",
        }
        assert verify_protected_corpus(data) is True

    def test_empty_manifest_with_raw_fails(self):
        data = {
            "manifest": {},
            "raw_scripts": {"momo-sw-001": "Some text"},
        }
        assert verify_protected_corpus(data) is False

    def test_partial_corruption_fails(self, corpus):
        protected = build_protected_corpus(corpus)
        # Tamper variant text
        protected["raw_scripts"]["momo-sw-001-v1"] = "Modified variant"
        assert verify_protected_corpus(protected) is False

    def test_multiple_scripts_verify(self):
        scripts = [
            ThreatScript(
                id=f"momo-sw-{i:03d}",
                language=Language.SWAHILI,
                network=Network.MPESA,
                attack_type=AttackType.SIM_SWAP,
                socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
                victim_persona=VictimPersona.STUDENT,
                canonical_script=f"Tuma pesa kwa namba hii tafadhali {i}.",
                red_flags=[RedFlag.REQUESTS_PIN],
            )
            for i in range(1, 4)
        ]
        corpus = ThreatCorpus(scripts=scripts)
        protected = build_protected_corpus(corpus)
        assert verify_protected_corpus(protected) is True

    def test_unicode_handling_in_verification(self):
        script = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.SIM_SWAP,
            socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
            victim_persona=VictimPersona.STUDENT,
            canonical_script="Tuma pesa kwa 07XX XXX XXX — ada ya usindikaji",
            red_flags=[RedFlag.REQUESTS_PIN],
        )
        corpus = ThreatCorpus(scripts=[script])
        protected = build_protected_corpus(corpus)
        assert verify_protected_corpus(protected) is True


# ── Public stub export tests ──────────────────────────────────────────────────


class TestExportPublicStub:
    def test_export_creates_file(self, corpus, tmp_path):
        output = tmp_path / "corpus.public.json"
        result = export_public_stub(output_path=str(output))
        assert result.exists()
        assert result == output

    def test_export_content_is_valid_json(self, corpus, tmp_path):
        output = tmp_path / "corpus.public.json"
        export_public_stub(output_path=str(output))
        with open(output) as f:
            data = json.load(f)
        assert "scripts" in data
        assert "version" in data
        assert "description" in data

    def test_export_replaces_scripts_with_hashes(self, corpus, tmp_path):
        output = tmp_path / "corpus.public.json"
        export_public_stub(output_path=str(output))
        with open(output) as f:
            data = json.load(f)

        script = data["scripts"][0]
        # The canonical_script should be a hash, not the original text
        assert len(script["canonical_script"]) == 64
        assert all(c in "0123456789abcdef" for c in script["canonical_script"])
        # Variants should also be hashes
        for variant_hash in script["variants"]:
            assert len(variant_hash) == 64

    def test_export_preserves_metadata(self, corpus, tmp_path):
        output = tmp_path / "corpus.public.json"
        export_public_stub(output_path=str(output))
        with open(output) as f:
            data = json.load(f)

        # export_public_stub uses build_corpus() internally (not the fixture),
        # so just verify the overall structure is correct
        assert len(data["scripts"]) >= 1
        first = data["scripts"][0]
        assert first["id"].startswith("momo-")
        assert "language" in first
        assert "network" in first
        assert "attack_type" in first
        assert len(first["red_flags"]) >= 1
        # Verify the script text is replaced with a hash
        assert len(first["canonical_script"]) == 64

    def test_export_creates_directory(self, tmp_path):
        """Export should create the parent directory if it doesn't exist.

        Note: export_public_stub() calls build_corpus() internally, so this
        is an integration test that depends on the full corpus being buildable.
        """
        output = tmp_path / "subdir" / "nested" / "corpus.public.json"
        result = export_public_stub(output_path=str(output))
        assert result.exists()
