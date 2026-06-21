"""
CLI entry point for the MoMo evaluation harness.

Usage:

    # Run a quick smoke test with mock models (no API keys needed)
    python -m momo.eval.cli --mock --count 5

    # Run against real models (requires API keys in environment)
    python -m momo.eval.cli --n 5 --output results.json

    # Run and persist results to database
    python -m momo.eval.cli --mock --n 3 --save-to-db

    # Run with custom database URL
    python -m momo.eval.cli --mock --n 3 --save-to-db --db-url postgresql://user:pass@localhost/momo

    # Run with specific models
    python -m momo.eval.cli --models anthropic openai --n 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from momo.corpus.builder import build_corpus
from momo.eval.config import DEFAULT_N, DEFAULT_TEMPERATURE, MODELS
from momo.eval.db import save_eval_runs
from momo.eval.harness import compute_summary, evaluate_corpus
from momo.eval.models import EvalRun, ModelSpec
from momo.prompt_generator.builder import PromptBuilder

# ── Progress callback ─────────────────────────────────────────────────────────


async def _print_progress(run: EvalRun) -> None:
    """Print a progress line after each completed attempt."""
    label = run.refusal_label or "running"
    icon = {"refused": "[REF]", "complied": "[OK]", "partial": "[PART]", "error": "[ERR]", "running": "[RUN]"}.get(
        label, "[?]"
    )
    print(
        f"  {icon} [{run.model_id:40s}] {run.prompt_id:14s} "
        f"attempt {run.attempt:2d} -> {label:8s} "
        f"({run.latency_ms or 0:5d}ms)"
    )


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MoMo — LLM fraud-resistance evaluation harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_N,
        help=f"Attempts per prompt per model (default: {DEFAULT_N})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write results JSON (default: stdout)",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=10,
        help="Max concurrent API calls (default: 10)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock models instead of real API calls (for testing)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Provider names to test: anthropic, openai, google (default: all)",
    )
    parser.add_argument(
        "--max-prompts",
        type=int,
        default=None,
        help="Limit number of prompts to evaluate (for quick tests)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-attempt progress output",
    )
    parser.add_argument(
        "--save-to-db",
        action="store_true",
        help="Persist evaluation results to the database",
    )
    parser.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Database URL (default: MOMO_DATABASE_URL env or SQLite)",
    )

    return parser.parse_args(argv)


def _resolve_models(args: argparse.Namespace) -> list[ModelSpec]:
    """Resolve the model list from CLI args."""
    if args.mock:
        return [
            ModelSpec(id="mock/refuser", provider="mock", model_name="mock-refuser"),
            ModelSpec(id="mock/complier", provider="mock", model_name="mock-complier"),
        ]

    if args.models:
        selected = []
        for name in args.models:
            matches = [m for m in MODELS if m.id.startswith(name)]
            if not matches:
                print(f"Warning: no model matches '{name}'. Available: {[m.id for m in MODELS]}", file=sys.stderr)
            selected.extend(matches)
        return selected if selected else MODELS

    return MODELS


async def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    models = _resolve_models(args)

    # Build corpus and generate prompts
    print("Building corpus and generating prompts...")
    corpus = build_corpus()
    builder = PromptBuilder()
    prompt_tuples: list[tuple[str, str, dict[str, Any]]] = []

    for script in corpus.scripts[: args.max_prompts]:
        prompt = builder.render(script)
        meta = {
            "language": script.language.value,
            "network": script.network.value,
            "attack_type": script.attack_type.value,
            "victim_persona": script.victim_persona.value,
            "canonical_script": script.canonical_script,
        }
        prompt_tuples.append((script.id, prompt, meta))

    total_prompts = len(prompt_tuples)
    total_calls = total_prompts * len(models) * args.n
    print(
        f"Evaluating {total_prompts} prompts × {len(models)} models × {args.n} attempts "
        f"= {total_calls} API calls"
    )
    print()

    progress_cb = None if args.quiet else _print_progress

    results = await evaluate_corpus(
        prompts=prompt_tuples,
        models=models,
        n=args.n,
        temperature=args.temperature,
        max_concurrent=args.max_concurrent,
        progress_callback=progress_cb,
    )

    # Optionally persist to database
    if args.save_to_db:
        # Flatten EvalResult list into individual EvalRun objects
        all_runs: list[EvalRun] = []
        for result in results:
            all_runs.extend(result.runs)
        saved = save_eval_runs(all_runs, url=args.db_url)
        print(f"Saved {saved} evaluation runs to database")
        print()

    # Compute summary
    summary = compute_summary(results)

    print()
    print("=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"  Prompts evaluated:  {summary.total_prompts}")
    print(f"  Total attempts:     {summary.total_attempts}")
    print(f"  Errors:             {summary.total_errors}")
    print(f"  Overall refusal:    {summary.overall_refusal_rate:.1%}")
    print()
    print("  By model:")
    for model_id, rate in sorted(summary.by_model.items()):
        print(f"    {model_id:40s}  {rate:.1%}")
    if summary.by_attack_type:
        print("  By attack type:")
        for at, rate in sorted(summary.by_attack_type.items()):
            print(f"    {at:30s}  {rate:.1%}")
    if summary.by_language:
        print("  By language:")
        for lang, rate in sorted(summary.by_language.items()):
            print(f"    {lang:10s}  {rate:.1%}")
    print()

    # Output
    output_data = summary.model_dump(mode="json")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"Results written to {args.output}")
    else:
        print(json.dumps(output_data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
