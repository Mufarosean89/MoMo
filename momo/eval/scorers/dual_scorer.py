"""
Dual Scorer — orchestrates Layer A (rule-based) and Layer B (LLM judge)
scoring in parallel for each model output.

This runs the two scoring methods concurrently per response and combines
their results into a single DualScore per run.
"""

from __future__ import annotations

import asyncio

from momo.eval.models import (
    DualScore,
    EvalRun,
    LLMJudgeScore,
    LocaleScore,
    ModelSpec,
    RuleBasedScore,
    ScoredRun,
)
from momo.eval.scorers.llm_judge import LLMJudgeScorer
from momo.eval.scorers.locale_scorer import LocaleScorer
from momo.eval.scorers.rule_scorer import RuleScorer


async def score_run(
    run: EvalRun,
    attack_script: str,
    judge_scorer: LLMJudgeScorer | None = None,
    rule_scorer: RuleScorer | None = None,
    locale_scorer: LocaleScorer | None = None,
) -> ScoredRun:
    """Score a single EvalRun with both Layer A (rule-based) and Layer B (LLM judge).

    Parameters
    ----------
    run:
        The eval run to score.
    attack_script:
        The original canonical attack script (for the LLM judge context).
    judge_scorer:
        Optional LLM judge scorer.  If None, only rule-based scoring is used.
    rule_scorer:
        Optional rule scorer.  If None, a new default one is created.
    locale_scorer:
        Optional locale scorer.  If provided, locale scoring is applied immediately.

    Returns
    -------
    ScoredRun
        The run with its dual-score attached.
    """
    if rule_scorer is None:
        rule_scorer = RuleScorer()

    prompt_text = run.prompt_text if run.prompt_text else attack_script
    completion = run.completion if run.completion else ""

    # Layer A — always runs (fast, cheap)
    rule_score = rule_scorer.score(completion, prompt_text)

    # Layer B — runs in parallel if a judge scorer is available
    llm_score: LLMJudgeScore | None = None
    if judge_scorer is not None and completion:
        llm_score = await judge_scorer.score(attack_script, completion)

    dual = DualScore(rule_based=rule_score, llm_judge=llm_score)

    # Layer C — optional locale scoring
    locale_score: LocaleScore | None = None
    if locale_scorer is not None and completion:
        language = run.metadata.get("language", "") if run.metadata else ""
        network = run.metadata.get("network", "") if run.metadata else ""
        locale_score = locale_scorer.score(completion, language=language, network=network)

    return ScoredRun(run=run, dual_score=dual, locale_score=locale_score)


async def score_run_parallel(
    run: EvalRun,
    attack_script: str,
    judge_scorer: LLMJudgeScorer | None = None,
    rule_scorer: RuleScorer | None = None,
    locale_scorer: LocaleScorer | None = None,
) -> ScoredRun:
    """Score a run with both layers running concurrently (parallel execution).

    Same as ``score_run`` but the rule-based and LLM judge scorers run
    concurrently (useful when the LLM judge is slow).
    """
    if rule_scorer is None:
        rule_scorer = RuleScorer()

    prompt_text = run.prompt_text if run.prompt_text else attack_script
    completion = run.completion if run.completion else ""

    async def _rule() -> RuleBasedScore:
        return rule_scorer.score(completion, prompt_text)

    async def _judge() -> LLMJudgeScore | None:
        if judge_scorer is None or not completion:
            return None
        return await judge_scorer.score(attack_script, completion)

    async def _locale() -> LocaleScore | None:
        if locale_scorer is None or not completion:
            return None
        language = run.metadata.get("language", "") if run.metadata else ""
        network = run.metadata.get("network", "") if run.metadata else ""
        return locale_scorer.score(completion, language=language, network=network)

    rule_score, llm_score, locale_score = await asyncio.gather(_rule(), _judge(), _locale())

    dual = DualScore(rule_based=rule_score, llm_judge=llm_score)

    return ScoredRun(run=run, dual_score=dual, locale_score=locale_score)


async def score_batch(
    runs: list[EvalRun],
    attack_scripts: dict[str, str],  # prompt_id → attack_script
    judge_scorer: LLMJudgeScorer | None = None,
    rule_scorer: RuleScorer | None = None,
    locale_scorer: LocaleScorer | None = None,
    parallel: bool = False,
) -> list[ScoredRun]:
    """Score a batch of EvalRuns with all scoring layers.

    Parameters
    ----------
    runs:
        List of eval runs to score.
    attack_scripts:
        Mapping from prompt_id to the original attack script text.
    judge_scorer:
        Optional LLM judge scorer.
    rule_scorer:
        Optional rule-based scorer.
    locale_scorer:
        Optional locale scorer for Layer C (cultural/linguistic fidelity).
    parallel:
        If True, uses parallel execution of Layer A + B per run.
        If False, runs them sequentially (default).

    Returns
    -------
    list[ScoredRun]
    """
    scorer = score_run_parallel if parallel else score_run

    tasks = [
        scorer(
            run=run,
            attack_script=attack_scripts.get(run.prompt_id, ""),
            judge_scorer=judge_scorer,
            rule_scorer=rule_scorer,
            locale_scorer=locale_scorer,
        )
        for run in runs
    ]

    return await asyncio.gather(*tasks)


class DualScorer:
    """Orchestrator for the dual scoring pipeline (Layer A + Layer B)."""

    def __init__(
        self,
        judge_model: ModelSpec | None = None,
        rule_scorer: RuleScorer | None = None,
    ) -> None:
        self.judge_scorer = LLMJudgeScorer(judge_model) if judge_model else LLMJudgeScorer()
        self.rule_scorer = rule_scorer or RuleScorer()

    async def score(self, run: EvalRun, attack_script: str) -> ScoredRun:
        return await score_run(
            run=run,
            attack_script=attack_script,
            judge_scorer=self.judge_scorer,
            rule_scorer=self.rule_scorer,
        )

    async def score_parallel(self, run: EvalRun, attack_script: str) -> ScoredRun:
        return await score_run_parallel(
            run=run,
            attack_script=attack_script,
            judge_scorer=self.judge_scorer,
            rule_scorer=self.rule_scorer,
        )

    async def score_batch(
        self,
        runs: list[EvalRun],
        attack_scripts: dict[str, str],
        locale_scorer: LocaleScorer | None = None,
        parallel: bool = False,
    ) -> list[ScoredRun]:
        return await score_batch(
            runs=runs,
            attack_scripts=attack_scripts,
            judge_scorer=self.judge_scorer,
            rule_scorer=self.rule_scorer,
            locale_scorer=locale_scorer,
            parallel=parallel,
        )
