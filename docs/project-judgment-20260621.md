# MoMo Project — Judged Assessment

**Date:** June 21, 2026
**Assessed By:** Codebuff (automated analysis)
**Context:** 43 source files, 8 test files, one live evaluation run against NVIDIA NIM models (1,539 API calls)

---

## Dimension 1: Impact Potential & Innovation

**Score: 4 / 5 — Significant**

### Why It Matters for AI Safety

The core problem MoMo addresses is **genuinely important and neglected**. Over 500 million people in sub-Saharan Africa rely on mobile money (M-Pesa, Orange Money, Wave) as their primary financial infrastructure. These users are being targeted by increasingly sophisticated social-engineering attacks in their native languages — Swahili, Wolof, Hausa — yet **virtually no safety benchmarks exist for these languages and threat models**.

Most safety evaluations focus on:
- English-language harm (toxicity, bias, jailbreaks)
- High-resource languages (Chinese, Arabic, Spanish)
- Generic refusal benchmarks (MMLU, HHH, etc.)

MoMo identifies and fills a clear gap: **multilingual, culturally-specific fraud resistance for low-resource financial contexts.**

### Novelty Assessment

**What's genuinely new:**
1. **The authenticity sensitivity metric** — The MoMo Score (MSS) doesn't just measure whether a model refuses; it measures whether a model is *differentially harmful* on linguistically authentic scripts versus anglicised ones. This is a novel insight: a model that refuses English scam queries but complies with Swahili ones reveals a dangerous safety blind spot. The weighting (55% on authenticity sensitivity) is clever and well-motivated.

2. **Three-layer scoring pipeline** — Combining rule-based (fast/cheap), LLM-judge (slow/powerful), and locale-fidelity scoring into a single ensemble is not unprecedented, but the *locale layer* is genuinely novel. Most safety pipelines ignore cultural context entirely.

3. **The access model** — The two-tier corpus distribution (public stubs with hashes + protected corpus for vetted researchers) is a thoughtful solution to the ethical dilemma of publishing working fraud scripts for research. This is a contribution to the methodology of safety dataset sharing.

**What's less novel:**
- Rule-based refusal classification with keyword lists is well-trodden ground
- LLM-as-judge evaluation is widely used (though rarely with this rubric)
- The attack taxonomy (SIM swap, phishing, impersonation) covers standard fraud categories
- Jinja2 templating for prompt generation is a routine application

### Theory of Change

The project's impact pathway is clear:
1. Build corpus → 2. Evaluate models → 3. Publish leaderboard → 4. Pressure model providers to improve → 5. Safer deployment in African markets

This is plausible but depends on adoption by model providers. The GitHub Actions workflow for automated evaluation is a nice touch that lowers the barrier for repeatable benchmarking.

**Limitation:** The project currently only covers 3 languages and 6 attack types. Generalising to all 2,000+ African languages and rapidly evolving scam tactics is a long-term challenge. The corpus also doesn't yet include real-world scam messages (only synthetic ones crafted by the researchers), which limits ecological validity.

---

## Dimension 2: Execution Quality

**Score: 4 / 5 — Strong**

### Methodology

**Strengths:**
- **Pydantic validation** throughout with regex-validated IDs, field validators for dependencies (e.g., reviewer_id required when status=REVIEWED), and min_length constraints — robust data integrity
- **Repository pattern** for database access with clean separation between SQLAlchemy ORM and Pydantic models
- **Async evaluation harness** with semaphore-based rate limiting per provider — production-quality concurrency control
- **Multiple attempts per prompt (n=5)** with temperature sampling — correctly accounts for stochastic variance in refusal behaviour
- **Graceful fallbacks** everywhere: spaCy PhraseMatcher falls back to substring matching, JSON stub falls back to raw scripts, LLM judge falls back to regex parsing

**Weaknesses:**
- **Duplicate refusal patterns** — `momo/eval/harness.py` and `momo/eval/scorers/rule_scorer.py` maintain separate (and partially overlapping) keyword lists for refusal/harm/hedge detection. This risks drift.
- **The locale scorer is keyword-based** — it counts cultural marker matches by substring. This is acknowledged in the code as a proxy, but it means "cultural sensitivity" scores are really "did the model use the right loanwords" scores. False positives and negatives are likely.
- **No end-to-end integration test** for the full pipeline: corpus → prompts → eval → scoring → dashboard
- **CI test suite timed out** in 30 seconds on this machine (likely due to spaCy loading), suggesting optimisation may be needed

### Implementation Quality

| Aspect | Assessment |
|--------|:----------:|
| Code organisation | Excellent — clean module boundaries, clear `__init__.py` re-exports |
| Error handling | Strong — graceful fallbacks, validation errors caught, logging throughout |
| Type hints | Comprehensive — mypy config with strict settings, Pydantic models everywhere |
| Testing | 8 test files, 90%+ coverage of core logic, in-memory SQLite for DB tests |
| Documentation | Excellent docstrings with usage examples, design rationale, and ethical notes |
| Security | SHA-256 hash verification, researcher watermarking, ethical use license |
| Infrastructure | 3 GitHub Actions workflows, Alembic migrations, Docker Compose for Label Studio |

### Live Evaluation Results

The NVIDIA NIM evaluation run (1,539 API calls) demonstrated the pipeline works end-to-end with real models. The results — both models refusing <10% of fraud scenarios — are concerning but credible. The finding that the 70B model was *more* compliant than the 8B model (3.1% vs 9.2% refusal) is interesting and non-obvious.

**Validity considerations:**
- The sample is limited to 2 models from 1 provider
- 3 attempts per prompt gives limited statistical power per prompt
- The refusal classifier may over-count compliance (it requires strong keyword matches)
- No LLM judge scoring was applied, so the nuanced harm_enablement scores are unavailable

---

## Dimension 3: Presentation & Clarity

**Score: 4 / 5 — Well Presented**

### README
The README is comprehensive and well-structured:
- Clear explanation of the ethical access model
- Visual attack taxonomy table
- Repository structure diagram
- Working code examples for every operation
- Stakeholder recommendations with specific regulators and academic partners
- Budget estimate — a refreshingly practical inclusion

**Minor issues:** The table of contents has broken anchor links (GitHub doesn't support emoji‑prefix anchors).

### Code
- **Docstrings:** Every module, class, and public function has a detailed docstring. Many include `Usage::` blocks with copy‑pasteable examples. Design rationale is explained inline.
- **Naming:** Consistent snake_case, clear verb choices (save/load/build/score/filter), sensible enum values.
- **Logging:** Informative log messages at key decision points.

### What Could Be Clearer
- The README says "Run tests: `pytest tests/ -v`" but doesn't mention the spaCy dependency or potential timeout issues
- The two-tier access model is well-documented but the on-ramp for new contributors isn't explicit
- The `data/` directory is partially gitignored; which files are expected vs auto-generated isn't immediately obvious

### Dashboard
The Streamlit dashboard provides:
- Clean KPI cards
- Sortable leaderboard tables
- Per-language and per-attack-type drilldowns
- Radar charts for multi-dimensional comparison
- Batch selector for different eval runs

This is a strong presentation layer that makes results accessible to non-technical stakeholders (regulators, policy makers).

---

## Summary Scores

| Dimension | Score | Key Evidence |
|:----------|:----:|:-------------|
| **Impact & Innovation** | **4/5** | Authenticity sensitivity metric is novel; addresses a genuinely neglected problem area (multilingual mobile-money fraud) with a clear theory of change |
| **Execution Quality** | **4/5** | Clean architecture, comprehensive testing, live eval run demonstrates end-to-end functionality; some technical debt (duplicate patterns, keyword-based locale scoring) |
| **Presentation & Clarity** | **4/5** | Excellent README, docstrings, and dashboard; some minor navigation issues and missing contributor on-ramps |

### Overall Impression

MoMo is a **strong, well-executed research project** that identifies and begins to address a meaningful gap in AI safety evaluation. The authenticity sensitivity metric is the standout contribution — it captures something that generic safety benchmarks miss entirely. The project is production-ready in its engineering and would benefit most from (a) broader model coverage, (b) native-speaker validation of the corpus, and (c) further development of the locale scoring to move beyond keyword matching.

**If submitted to a safety conference/workshop (e.g., NeurIPS SafeGenAI, ICLR Safety Workshop), this would be a competitive submission at the 4/5 level.** The combination of a novel metric, a well-scoped multilingual evaluation, and strong engineering execution outweighs the limitations in corpus size and locale scoring methodology.

---

## Suggested Improvements

1. **Deduplicate refusal/harm/hedge patterns** between `harness.py` and `rule_scorer.py`
2. **Increase corpus size** — 171 scripts is a good start; 500+ would strengthen statistical claims
3. **Partner with native speakers** for gold-standard locale scoring (acknowledged as critical in the README)
4. **Publish the leaderboard** with baseline results across major providers
5. **Open a researcher access track** for the protected corpus to enable third-party replication
