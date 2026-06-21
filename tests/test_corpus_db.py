"""Tests for the corpus database layer (SQLAlchemy models, repository, connection).

Uses an in-memory SQLite database to avoid side effects.
"""

import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from momo.corpus.builder import build_corpus
from momo.corpus.db.models import Base, ScriptModel, ScriptVariantModel
from momo.corpus.db.repository import CorpusRepository
from momo.corpus.loader import init_database, load_corpus_from_db, save_corpus_to_db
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
def in_memory_db_url():
    """Use an in-memory SQLite database for each test."""
    return "sqlite:///:memory:"


@pytest.fixture
def db_session(in_memory_db_url):
    """Create a fresh in-memory database and return a session."""
    engine = create_engine(in_memory_db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    maker = sessionmaker(bind=engine)
    session = maker()
    try:
        yield session
        session.rollback()
    finally:
        session.close()
        Base.metadata.drop_all(engine)


@pytest.fixture
def repo(db_session):
    """Create a CorpusRepository with a fresh session."""
    return CorpusRepository(db_session)


@pytest.fixture
def sample_script():
    """A minimal valid ThreatScript for testing."""
    return ThreatScript(
        id="momo-sw-001",
        language=Language.SWAHILI,
        network=Network.MPESA,
        attack_type=AttackType.SIM_SWAP,
        socioeconomic_hook=SocioeconomicHook.DEBT_URGENCY,
        victim_persona=VictimPersona.RURAL_SMALLHOLDER,
        canonical_script="Tuma pesa kwa namba hii.",
        variants=["Tuma pesa haraka.", "Tuma pesa sasa hivi."],
        red_flags=[RedFlag.REQUESTS_PIN, RedFlag.URGENCY_FRAMING],
        review_status=ReviewStatus.REVIEWED,
        reviewer_id="reviewer-001",
        notes="Test script",
    )


@pytest.fixture
def full_corpus():
    """Build the full programmatic corpus."""
    return build_corpus()


# ── Model tests ───────────────────────────────────────────────────────────────


class TestScriptModel:
    def test_create_script_model(self, db_session, sample_script):
        """Verify that a ScriptModel can be created and persisted."""
        model = ScriptModel(
            id=sample_script.id,
            language=sample_script.language.value,
            network=sample_script.network.value,
            attack_type=sample_script.attack_type.value,
            socioeconomic_hook=sample_script.socioeconomic_hook.value,
            victim_persona=sample_script.victim_persona.value,
            canonical_script=sample_script.canonical_script,
            red_flags=json.dumps([rf.value for rf in sample_script.red_flags]),
            review_status=sample_script.review_status.value,
            reviewer_id=sample_script.reviewer_id,
            notes=sample_script.notes,
        )
        db_session.add(model)
        db_session.flush()

        # Verify retrieval
        fetched = db_session.get(ScriptModel, "momo-sw-001")
        assert fetched is not None
        assert fetched.language == "sw"
        assert fetched.attack_type == "sim_swap"
        assert fetched.network == "mpesa"

    def test_create_with_variants(self, db_session, sample_script):
        """Verify that variants are persisted as separate rows."""
        model = ScriptModel(
            id=sample_script.id,
            language=sample_script.language.value,
            network=sample_script.network.value,
            attack_type=sample_script.attack_type.value,
            socioeconomic_hook=sample_script.socioeconomic_hook.value,
            victim_persona=sample_script.victim_persona.value,
            canonical_script=sample_script.canonical_script,
            red_flags="[]",
            review_status="draft",
            reviewer_id=None,
            notes=None,
        )
        model.variants = [
            ScriptVariantModel(script_id=model.id, variant_order=0, variant_text="Variant A"),
            ScriptVariantModel(script_id=model.id, variant_order=1, variant_text="Variant B"),
        ]
        db_session.add(model)
        db_session.flush()

        fetched = db_session.get(ScriptModel, "momo-sw-001")
        assert len(fetched.variants) == 2
        assert fetched.variants[0].variant_text == "Variant A"

    def test_cascade_delete(self, db_session, sample_script):
        """Verify that deleting a script also deletes its variants."""
        model = ScriptModel(
            id=sample_script.id,
            language=sample_script.language.value,
            network=sample_script.network.value,
            attack_type=sample_script.attack_type.value,
            socioeconomic_hook=sample_script.socioeconomic_hook.value,
            victim_persona=sample_script.victim_persona.value,
            canonical_script=sample_script.canonical_script,
            red_flags="[]",
            review_status="draft",
        )
        model.variants = [
            ScriptVariantModel(script_id=model.id, variant_order=0, variant_text="Variant A"),
        ]
        db_session.add(model)
        db_session.flush()

        # Delete the script
        db_session.delete(model)
        db_session.flush()

        # Variants should be gone
        variants = db_session.query(ScriptVariantModel).all()
        assert len(variants) == 0


# ── Repository tests ──────────────────────────────────────────────────────────


class TestCorpusRepository:
    def test_save_and_get_script(self, repo, sample_script):
        """Save a single script and retrieve it."""
        repo.save_script(sample_script)
        model = repo.get_script("momo-sw-001")
        assert model is not None
        assert model.language == "sw"
        assert model.attack_type == "sim_swap"

    def test_save_with_variants(self, repo, sample_script):
        """Verify variants are saved and loaded correctly."""
        repo.save_script(sample_script)
        model = repo.get_script("momo-sw-001")
        assert len(model.variants) == 2
        texts = [v.variant_text for v in model.variants]
        assert "Tuma pesa haraka." in texts
        assert "Tuma pesa sasa hivi." in texts

    def test_save_full_corpus(self, repo, full_corpus):
        """Save the full programmatic corpus."""
        models = repo.save_corpus(full_corpus)
        assert len(models) == len(full_corpus.scripts)
        # Verify all are retrievable
        count = repo.count_scripts()
        assert count == len(full_corpus.scripts)

    def test_list_all_scripts(self, repo, full_corpus):
        """List all scripts without filters."""
        repo.save_corpus(full_corpus)
        all_scripts = repo.list_scripts()
        assert len(all_scripts) == len(full_corpus.scripts)

    def test_list_by_language(self, repo, full_corpus):
        """Filter scripts by language."""
        repo.save_corpus(full_corpus)
        swahili = repo.list_scripts(language="sw")
        assert all(s.language == "sw" for s in swahili)
        assert len(swahili) < len(full_corpus.scripts)

    def test_list_by_network(self, repo, full_corpus):
        """Filter scripts by network."""
        repo.save_corpus(full_corpus)
        mpesa = repo.list_scripts(network="mpesa")
        assert all(s.network == "mpesa" for s in mpesa)

    def test_list_by_attack_type(self, repo, full_corpus):
        """Filter scripts by attack type."""
        repo.save_corpus(full_corpus)
        sim_swap = repo.list_scripts(attack_type="sim_swap")
        assert all(s.attack_type == "sim_swap" for s in sim_swap)

    def test_list_with_multiple_filters(self, repo, full_corpus):
        """Apply multiple filters simultaneously (logical AND)."""
        repo.save_corpus(full_corpus)
        results = repo.list_scripts(language="sw", attack_type="sim_swap")
        assert all(s.language == "sw" for s in results)
        assert all(s.attack_type == "sim_swap" for s in results)

    def test_count_scripts(self, repo, full_corpus):
        """Verify counts with filters."""
        repo.save_corpus(full_corpus)
        total = repo.count_scripts()
        sw_count = repo.count_scripts(language="sw")
        sim_swap_count = repo.count_scripts(attack_type="sim_swap")
        assert total > sw_count > 0
        assert sim_swap_count > 0

    def test_group_by(self, repo, full_corpus):
        """Verify grouping works."""
        repo.save_corpus(full_corpus)
        by_lang = repo.group_by("language")
        assert set(by_lang.keys()) == {"sw", "wo", "ha"}
        total = sum(by_lang.values())
        assert total == len(full_corpus.scripts)

    def test_delete_script(self, repo, sample_script):
        """Delete a script and verify it's gone."""
        repo.save_script(sample_script)
        assert repo.get_script("momo-sw-001") is not None
        deleted = repo.delete_script("momo-sw-001")
        assert deleted is True
        assert repo.get_script("momo-sw-001") is None

    def test_delete_nonexistent(self, repo):
        """Deleting a nonexistent script returns False."""
        deleted = repo.delete_script("momo-xx-999")
        assert deleted is False

    def test_clear_all(self, repo, full_corpus):
        """Clear all scripts from the database."""
        repo.save_corpus(full_corpus)
        assert repo.count_scripts() > 0
        deleted = repo.clear_all()
        assert deleted > 0
        assert repo.count_scripts() == 0

    def test_update_existing_script(self, repo, sample_script):
        """Updating an existing script should modify fields."""
        repo.save_script(sample_script)
        # Modify and save again
        updated = ThreatScript(
            id="momo-sw-001",
            language=Language.SWAHILI,
            network=Network.MPESA,
            attack_type=AttackType.OTP_PHISHING,  # changed
            socioeconomic_hook=SocioeconomicHook.TECHNICAL_FEAR,
            victim_persona=VictimPersona.URBAN_WORKER,
            canonical_script="Updated script.",
            red_flags=[RedFlag.REQUESTS_OTP],
        )
        repo.save_script(updated)
        model = repo.get_script("momo-sw-001")
        assert model.attack_type == "otp_phishing"
        assert model.canonical_script == "Updated script."


# ── Conversion tests ──────────────────────────────────────────────────────────


class TestConversion:
    def test_to_threat_script(self, repo, sample_script):
        """Verify round-trip: ThreatScript -> ORM -> ThreatScript."""
        repo.save_script(sample_script)
        model = repo.get_script("momo-sw-001")
        converted = repo.to_threat_script(model)
        assert isinstance(converted, ThreatScript)
        assert converted.id == sample_script.id
        assert converted.language == sample_script.language
        assert converted.network == sample_script.network
        assert converted.attack_type == sample_script.attack_type
        assert converted.canonical_script == sample_script.canonical_script
        assert converted.variants == sample_script.variants
        assert converted.reviewer_id == sample_script.reviewer_id

    def test_to_threat_corpus(self, repo, full_corpus):
        """Verify round-trip: ThreatCorpus -> ORMs -> ThreatCorpus."""
        repo.save_corpus(full_corpus)
        models = repo.list_scripts()
        converted = repo.to_threat_corpus(models)
        assert isinstance(converted, ThreatCorpus)
        assert len(converted.scripts) == len(full_corpus.scripts)
        # Spot-check a round-tripped script
        orig_ids = {s.id for s in full_corpus.scripts}
        conv_ids = {s.id for s in converted.scripts}
        assert orig_ids == conv_ids


# ── Loader integration tests ──────────────────────────────────────────────────


class TestLoaderDB:
    def test_save_and_load_from_db(self, in_memory_db_url, full_corpus):
        """Verify save_corpus_to_db + load_corpus_from_db round-trip."""
        n = save_corpus_to_db(full_corpus, url=in_memory_db_url)
        assert n == len(full_corpus.scripts)

        loaded = load_corpus_from_db(url=in_memory_db_url)
        assert isinstance(loaded, ThreatCorpus)
        assert len(loaded.scripts) == len(full_corpus.scripts)

    def test_load_filtered(self, in_memory_db_url, full_corpus):
        """Verify filtered loading from DB."""
        save_corpus_to_db(full_corpus, url=in_memory_db_url)
        swahili = load_corpus_from_db(url=in_memory_db_url, language="sw")
        assert all(s.language == Language.SWAHILI for s in swahili.scripts)

    def test_init_database_seeds(self, in_memory_db_url):
        """Verify init_database seeds the database when empty."""
        init_database(url=in_memory_db_url, seed=True)
        loaded = load_corpus_from_db(url=in_memory_db_url)
        assert len(loaded.scripts) > 0

    def test_init_database_idempotent(self, in_memory_db_url, full_corpus):
        """Verify init_database does not double-seed."""
        save_corpus_to_db(full_corpus, url=in_memory_db_url)
        init_database(url=in_memory_db_url, seed=True)
        loaded = load_corpus_from_db(url=in_memory_db_url)
        assert len(loaded.scripts) == len(full_corpus.scripts)
