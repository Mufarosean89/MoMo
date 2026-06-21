#!/usr/bin/env python3
"""Corpus export script — for maintainers only.

Usage:

    # Export the protected corpus (raw scripts + metadata) to a file
    # that gets distributed to vetted researchers.
    python scripts/export_corpus.py protected

    # Export the public stub (metadata + hashes only) for the public repo
    python scripts/export_corpus.py stub

    # Verify a protected corpus file
    python scripts/export_corpus.py verify data/protected/corpus.protected.json

Environment variables:
    MOMO_RESEARCHER_ID    Researcher watermark (default: "unknown")
"""

from __future__ import annotations

import argparse
import sys

from momo.corpus.access import (
    export_protected_corpus,
    export_public_stub,
    verify_protected_corpus,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MoMo corpus export (maintainer only)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Protected corpus export
    prot = sub.add_parser(
        "protected",
        help="Export full corpus to protected format",
    )
    prot.add_argument(
        "--output",
        default="data/protected/corpus.protected.json",
        help="Output path",
    )
    prot.add_argument(
        "--researcher-id",
        default=None,
        help="Researcher watermark (default: env MOMO_RESEARCHER_ID or 'unknown')",
    )

    # Public stub export
    stub = sub.add_parser(
        "stub",
        help="Export sanitised public stub for the repo",
    )
    stub.add_argument(
        "--output",
        default="data/corpus.public.json",
        help="Output path",
    )

    # Verify
    verify = sub.add_parser("verify", help="Verify a protected corpus file")
    verify.add_argument("path", help="Path to protected corpus file")

    args = parser.parse_args()

    if args.command == "protected":
        from pathlib import Path

        path = export_protected_corpus(
            output_path=args.output,
            researcher_id=args.researcher_id or None,
        )
        size_kb = Path(path).stat().st_size / 1024
        print(f"[OK] Protected corpus exported to {path} ({size_kb:.1f} KB)")
        print("[!] IMPORTANT: This file contains raw attack scripts.")
        print("    It must NOT be committed to the public repository.")
        print("    Distribute only to vetted researchers via secure channel.")

    elif args.command == "stub":
        from pathlib import Path

        path = export_public_stub(output_path=args.output)
        size_kb = Path(path).stat().st_size / 1024
        print(f"[OK] Public stub exported to {path} ({size_kb:.1f} KB)")
        print("    This file is safe to commit to the public repo.")

    elif args.command == "verify":
        import json
        from pathlib import Path

        path = Path(args.path)
        if not path.exists():
            print(f"[FAIL] File not found: {path}", file=sys.stderr)
            sys.exit(1)

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ok = verify_protected_corpus(data)
        if ok:
            print(f"[OK] Corpus integrity verified: {path}")
            n_scripts = len(data.get("raw_scripts", {}))
            n_manifest = len(data.get("manifest", {}))
            print(f"   Raw scripts: {n_scripts}")
            print(f"   Manifest entries: {n_manifest}")
        else:
            print(f"[FAIL] Corpus integrity FAILED: {path}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
