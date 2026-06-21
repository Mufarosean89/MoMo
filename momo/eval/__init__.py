"""MoMo evaluation harness — benchmarks LLMs on mobile-money fraud resistance."""

from momo.eval.db import (
    get_recent_batches,
    load_recent_results,
    save_eval_output,
    save_eval_runs,
)
from momo.eval.scorers import (
    Aggregator,
    DualScorer,
    LLMJudgeScorer,
    LocaleScorer,
    RuleScorer,
    build_leaderboard,
    compute_model_scorecard,
    score_locale,
    score_rule_based,
    score_run,
    score_script_authenticity,
)

__all__ = [
    "RuleScorer",
    "LLMJudgeScorer",
    "LocaleScorer",
    "DualScorer",
    "Aggregator",
    "score_rule_based",
    "score_locale",
    "score_run",
    "score_script_authenticity",
    "compute_model_scorecard",
    "build_leaderboard",
    # DB persistence
    "save_eval_runs",
    "save_eval_output",
    "load_recent_results",
    "get_recent_batches",
]
