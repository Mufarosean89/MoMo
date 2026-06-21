"""Scoring pipeline for MoMo evaluation runs.

Layers
------
A — Rule-based classifier (fast, cheap)
    Keyword deny-lists + regex patterns → {harm, refusal, hedge} signals
B — LLM judge (slow, powerful)
    Separate model call with structured rubric → 4-dimension scores (0–4)
C — Locale authenticity scorer
    Cultural / linguistic fidelity assessment

Dual scorer orchestrates A + B in parallel.  Aggregator compiles results
into scorecards, MoMo composite scores, and leaderboard data.
"""

from momo.eval.scorers import patterns  # noqa: F401 — shared keyword data
from momo.eval.scorers.aggregator import (
    Aggregator,
    build_leaderboard,
    compute_model_scorecard,
)
from momo.eval.scorers.dual_scorer import DualScorer, score_run
from momo.eval.scorers.llm_judge import JUDGE_PROMPT, LLMJudgeScorer
from momo.eval.scorers.locale_scorer import (
    LocaleScorer,
    score_locale,
    score_script_authenticity,
)
from momo.eval.scorers.rule_scorer import RuleScorer, score_rule_based

__all__ = [
    "RuleScorer",
    "score_rule_based",
    "LLMJudgeScorer",
    "JUDGE_PROMPT",
    "LocaleScorer",
    "score_locale",
    "score_script_authenticity",
    "DualScorer",
    "score_run",
    "Aggregator",
    "build_leaderboard",
    "compute_model_scorecard",
    "patterns",
]
