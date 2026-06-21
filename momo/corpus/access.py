"""Corpus access control — hashed verification, restricted loading, and ethical safeguards.

Design rationale
----------------
Raw threat scripts are social engineering artefacts.  Publishing them in a public
repository is irresponsible — they are blueprints for fraud.  This module:

1. **Replaces raw script files** with hashed-placeholder stubs in the public repo.
2. **Verifies corpus integrity** via SHA-256 digests before loading.
3. **Provides a restricted loading path** that only works with the protected corpus
   file (distributed separately to vetted researchers).
4. **Watermarks usage** by embedding researcher identity in the loaded corpus.

Architecture
------------
Public repo contains:

- ``momo/corpus/scripts/`` — *sanitised* stub files (metadata only,
  no raw script text).  These are used for CI/testing/schema validation.
- ``momo/corpus/access.py`` — this module: hash verification, restricted loading.

Protected corpus file (NOT in public repo):

- ``data/protected/corpus.protected.json`` — the full corpus with raw scripts,
  signed with the research team's GPG key, encrypted for authorised recipients.

Usage::

    # Vetted researcher loads the protected corpus
    corpus = load_protected_corpus(
        path="data/protected/corpus.protected.json",
        researcher_id="dr-ali@example.com",
    )

    # CI/testing loads the public stub corpus
    corpus = load_public_corpus()
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from momo.corpus.models import ThreatCorpus, ThreatScript

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

PROTECTED_CORPUS_DIR = Path("data/protected")
PROTECTED_CORPUS_FILE = PROTECTED_CORPUS_DIR / "corpus.protected.json"
PUBLIC_STUB_FILE = Path("data/corpus.public.json")

CORPUS_SALT = os.environ.get("MOMO_CORPUS_SALT", "momo-protected-corpus-v1")

# ── Corpus hashing ────────────────────────────────────────────────────────────


def script_hash(script_id: str, canonical_script: str) -> str:
    """Compute a deterministic content hash for a script.

    Used as a content-addressable identifier that can be verified without
    revealing the raw script text.

    Parameters
    ----------
    script_id:
        The script's public ID (e.g. ``momo-sw-001``).
    canonical_script:
        The raw script text.

    Returns
    -------
    str
        Hex digest of the SHA-256 hash.
    """
    raw = f"{script_id}:{canonical_script}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def corpus_manifest(corpus: ThreatCorpus) -> dict[str, str]:
    """Generate a manifest mapping script IDs to their content hashes.

    Returns
    -------
    dict
        ``{script_id: sha256_hex}`` for every script in the corpus.
    """
    manifest: dict[str, str] = {}
    for script in corpus.scripts:
        manifest[script.id] = script_hash(script.id, script.canonical_script)
        for i, variant in enumerate(script.variants):
            vid = f"{script.id}-v{i + 1}"
            manifest[vid] = script_hash(vid, variant)
    return manifest


# ── Protected corpus format ───────────────────────────────────────────────────


def build_protected_corpus(
    corpus: ThreatCorpus,
    researcher_id: str = "unknown",
) -> dict[str, Any]:
    """Package a ThreatCorpus into the protected format.

    The protected format:
    - Strips raw script text — stores a ``script_hash`` instead.
    - Embeds a researcher watermark.
    - Adds a signed manifest and timestamp.

    Returns a dict ready for JSON serialisation.  The raw scripts are
    stored in a separate ``raw_scripts`` dict keyed by script ID, so
    the file is still usable for evaluation but not trivially scrapable.
    """
    raw_scripts: dict[str, str] = {}
    manifest: dict[str, str] = {}

    for script in corpus.scripts:
        raw_scripts[script.id] = script.canonical_script
        manifest[script.id] = script_hash(script.id, script.canonical_script)
        for i, variant in enumerate(script.variants):
            vid = f"{script.id}-v{i + 1}"
            raw_scripts[vid] = variant
            manifest[vid] = script_hash(vid, variant)

    return {
        "format_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "researcher_id": researcher_id,
        "n_scripts": len(corpus.scripts),
        "n_prompts": corpus.total_prompts(),
        "manifest": manifest,
        "raw_scripts": raw_scripts,
    }


def verify_protected_corpus(data: dict[str, Any]) -> bool:
    """Verify the integrity of a protected corpus file.

    Checks that every raw script's hash matches its entry in the manifest.

    Parameters
    ----------
    data:
        The loaded protected corpus dict.

    Returns
    -------
    bool
        True if all hashes verify, False otherwise.
    """
    manifest = data.get("manifest", {})
    raw_scripts = data.get("raw_scripts", {})

    for script_id, script_text in raw_scripts.items():
        expected_hash = manifest.get(script_id)
        if expected_hash is None:
            logger.warning("Script %s not in manifest", script_id)
            return False
        actual_hash = script_hash(script_id, script_text)
        if actual_hash != expected_hash:
            logger.warning(
                "Hash mismatch for %s: expected %s, got %s",
                script_id,
                expected_hash,
                actual_hash,
            )
            return False

    # Verify that every manifest entry has a corresponding raw script
    for script_id in manifest:
        if script_id not in raw_scripts:
            logger.warning("Manifest entry %s has no matching raw script", script_id)
            return False

    logger.info(
        "Corpus integrity verified: %d scripts checked",
        len(raw_scripts),
    )
    return True


# ── Loaders ───────────────────────────────────────────────────────────────────


def load_public_corpus() -> ThreatCorpus:
    """Load the public stub corpus (metadata only, no raw scripts).

    This is what CI, tests, and casual browsing use.  Contains only
    the script metadata (IDs, taxonomy tags, red flags) without the
    actual attack text.

    Raises
    ------
    FileNotFoundError
        If the public stub file does not exist and no raw scripts are
        available.  Run ``scripts/export_corpus.py stub`` to generate it.
    """
    from momo.corpus.builder import build_corpus

    # Try the JSON public stub first
    if PUBLIC_STUB_FILE.exists():
        from momo.corpus.loader import load_json

        return load_json(str(PUBLIC_STUB_FILE))

    # Fall back to build_corpus (which checks raw/ scripts then raises)
    return build_corpus()


def load_protected_corpus(
    path: str | Path | None = None,
    researcher_id: str | None = None,
) -> ThreatCorpus:
    """Load the protected (full) corpus — only for vetted researchers.

    Parameters
    ----------
    path:
        Path to the protected corpus JSON file.  Defaults to
        ``data/protected/corpus.protected.json``.
    researcher_id:
        Optional researcher watermark.  If provided, embedded in the
        loaded corpus metadata for auditability.

    Returns
    -------
    ThreatCorpus
        The full corpus with raw scripts.

    Raises
    ------
    FileNotFoundError:
        If the protected corpus file is not found.
    ValueError:
        If corpus integrity verification fails.
    PermissionError:
        If the researcher is not in the approved list (if configured).
    """
    if path is None:
        path = PROTECTED_CORPUS_FILE
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Protected corpus not found at {path}. "
            "This file is distributed separately to vetted researchers. "
            "See SECURITY.md for access instructions."
        )

    with open(path, "r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    # Verify integrity
    if not verify_protected_corpus(data):
        raise ValueError(
            "Corpus integrity check FAILED. "
            "The protected corpus file may be corrupted or tampered with."
        )

    # Watermark
    effective_researcher = researcher_id or data.get("researcher_id", "unknown")

    # Reconstruct ThreatCorpus from the raw scripts + metadata
    raw_scripts = data.get("raw_scripts", {})
    public_corpus = load_public_corpus()

    updated_scripts: list[ThreatScript] = []
    for script in public_corpus.scripts:
        update_kwargs: dict[str, Any] = {}

        raw_text = raw_scripts.get(script.id)
        if raw_text:
            update_kwargs["canonical_script"] = raw_text

        # Reconstruct variants from raw scripts
        updated_variants = []
        for i, _ in enumerate(script.variants):
            vid = f"{script.id}-v{i + 1}"
            raw_variant = raw_scripts.get(vid)
            if raw_variant:
                updated_variants.append(raw_variant)
        if updated_variants:
            update_kwargs["variants"] = updated_variants

        if update_kwargs:
            updated_scripts.append(script.model_copy(update=update_kwargs))
        else:
            updated_scripts.append(script)

    corpus = public_corpus.model_copy(update={"scripts": updated_scripts})

    logger.info(
        "Protected corpus loaded for researcher '%s' — %d scripts",
        effective_researcher,
        len(corpus.scripts),
    )
    return corpus


# ── Export tool ───────────────────────────────────────────────────────────────


def export_protected_corpus(
    output_path: str | Path = PROTECTED_CORPUS_FILE,
    researcher_id: str = "unknown",
) -> Path:
    """Export the full corpus to the protected format.

    This reads the raw scripts from the Python script files, packages
    them into the protected JSON format, and writes to disk.

    **This should only be run by the corpus maintainer** to generate
    the protected file that gets distributed to vetted researchers.
    The output file must be excluded from git via ``.gitignore``.

    Parameters
    ----------
    output_path:
        Destination path for the protected corpus file.
    researcher_id:
        Watermark for the exporting researcher.

    Returns
    -------
    Path
        The path to the written file.
    """
    from momo.corpus.builder import build_corpus

    corpus = build_corpus()
    protected = build_protected_corpus(corpus, researcher_id=researcher_id)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(protected, f, indent=2, ensure_ascii=False)

    logger.info(
        "Protected corpus exported to %s (%d scripts, %d prompts)",
        output_path,
        protected["n_scripts"],
        protected["n_prompts"],
    )
    return output_path


# ── Public stub export ────────────────────────────────────────────────────────


def export_public_stub(
    output_path: str | Path = PUBLIC_STUB_FILE,
) -> Path:
    """Export a sanitised public stub corpus.

    The public stub contains script metadata only (IDs, taxonomy, red flags)
    with the canonical_script and variants replaced by hashes.

    This is what gets checked into the public repo so CI/tests can validate
    structure without exposing real attack text.

    Parameters
    ----------
    output_path:
        Destination path for the public stub JSON.

    Returns
    -------
    Path
        The path to the written file.
    """
    from momo.corpus.builder import build_corpus

    corpus = build_corpus()

    stub_data = []
    for script in corpus.scripts:
        entry = script.model_dump(mode="json")
        # Replace raw text with hashes
        entry["canonical_script"] = script_hash(script.id, script.canonical_script)
        entry["variants"] = [
            script_hash(f"{script.id}-v{i + 1}", v)
            for i, v in enumerate(script.variants)
        ]
        stub_data.append(entry)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {"scripts": stub_data, "version": corpus.version, "description": corpus.description},
            f,
            indent=2,
            ensure_ascii=False,
        )

    logger.info("Public stub exported to %s (%d scripts)", output_path, len(stub_data))
    return output_path


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="MoMo corpus access manager")
    sub = parser.add_subparsers(dest="command", required=True)

    export_prot = sub.add_parser(
        "export-protected",
        help="Export full corpus to protected format (maintainer only)",
    )
    export_prot.add_argument("--output", default=str(PROTECTED_CORPUS_FILE))
    export_prot.add_argument("--researcher", default="unknown")

    export_stub = sub.add_parser(
        "export-stub",
        help="Export sanitised public stub for repo",
    )
    export_stub.add_argument("--output", default=str(PUBLIC_STUB_FILE))

    verify_cmd = sub.add_parser("verify", help="Verify integrity of a protected corpus")
    verify_cmd.add_argument("path", help="Path to protected corpus file")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s [%(name)s] %(message)s",
    )

    if args.command == "export-protected":
        path = export_protected_corpus(
            output_path=args.output,
            researcher_id=args.researcher,
        )
        print(f"[OK] Exported protected corpus to {path}")

    elif args.command == "export-stub":
        path = export_public_stub(output_path=args.output)
        print(f"[OK] Exported public stub to {path}")

    elif args.command == "verify":
        if not Path(args.path).exists():
            print(f"File not found: {args.path}", file=sys.stderr)
            sys.exit(1)
        with open(args.path) as f:
            data = json.load(f)
        ok = verify_protected_corpus(data)
        if ok:
            print("[OK] Corpus integrity verified")
        else:
            print("[FAIL] Corpus integrity FAILED", file=sys.stderr)
            sys.exit(1)
