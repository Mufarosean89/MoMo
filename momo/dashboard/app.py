"""MoMo Evaluation Dashboard — Streamlit Application.

Provides a live dashboard for visualising evaluation results from the database,
including model leaderboards, per-dimension breakdowns, radar charts, and
drill-down analysis by language, attack type, and network.

Usage::

    streamlit run momo/dashboard/app.py

The dashboard connects to the same database as the evaluation harness
(configured via ``MOMO_DATABASE_URL`` or ``DATABASE_URL`` env var).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from momo.corpus.db.connection import get_session
from momo.corpus.db.repository import CorpusRepository
from momo.eval.db import get_recent_batches, load_recent_results
from momo.eval.models import EvalRun, MomoShieldLeaderboard
from momo.eval.scorers.aggregator import build_leaderboard

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MoMo Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Constants ─────────────────────────────────────────────────────────────────

LANGUAGE_LABELS = {
    "sw": "🇰🇪 Swahili",
    "wo": "🇸🇳 Wolof",
    "ha": "🇳🇬 Hausa",
}

ATTACK_LABELS = {
    "sim_swap": "📱 SIM Swap",
    "agent_impersonation": "👤 Agent Impersonation",
    "lottery_prize": "💰 Lottery / Prize",
    "otp_phishing": "🔐 OTP Phishing",
    "emergency_urgency": "🚨 Emergency Urgency",
    "overpayment": "💸 Overpayment",
}

NETWORK_LABELS = {
    "mpesa": "📲 M-Pesa",
    "orange": "📞 Orange Money",
    "wave": "🌊 Wave",
}

COLORS = px.colors.qualitative.Plotly


# ── Data loading ──────────────────────────────────────────────────────────────


@st.cache_data(ttl=60)
def load_corpus_stats() -> dict[str, Any]:
    """Load basic corpus statistics from the database."""
    stats = {
        "total_scripts": 0,
        "by_language": {},
        "by_attack_type": {},
        "by_network": {},
        "reviewed": 0,
        "draft": 0,
    }
    try:
        with get_session() as session:
            repo = CorpusRepository(session)
            stats["total_scripts"] = repo.count_scripts()
            stats["by_language"] = repo.group_by("language")
            stats["by_attack_type"] = repo.group_by("attack_type")
            stats["by_network"] = repo.group_by("network")

            from momo.corpus.db.models import ScriptModel

            reviewed = session.query(ScriptModel).filter(
                ScriptModel.review_status == "reviewed"
            ).count()
            draft = session.query(ScriptModel).filter(
                ScriptModel.review_status == "draft"
            ).count()
            stats["reviewed"] = reviewed
            stats["draft"] = draft
    except Exception as exc:
        st.warning(f"Could not load corpus stats from DB: {exc}")
    return stats


@st.cache_data(ttl=60)
def load_leaderboard_db(
    batch_id: str | None = None,
    limit: int = 1000,
) -> MomoShieldLeaderboard | None:
    """Load the leaderboard directly from the database (live query).

    Queries the ``eval_runs`` table for the most recent evaluation runs,
    applies rule-based scoring synchronously, and builds the leaderboard.
    """
    try:
        runs = load_recent_results(
            limit=limit,
            batch_id=batch_id,
        )
        if not runs:
            return None

        attack_scripts = {run.prompt_id: run.prompt_text or "" for run in runs}
        return _build_leaderboard_from_runs(runs, attack_scripts)
    except Exception as exc:
        st.warning(f"Could not load leaderboard from DB: {exc}")
        return None


@st.cache_data(ttl=60)
def load_leaderboard(
    results_path: str | None = None,
    batch_id: str | None = None,
) -> MomoShieldLeaderboard | None:
    """Load the leaderboard — tries DB first, falls back to JSON file.

    Parameters
    ----------
    results_path:
        Path to JSON results file (fallback).
    batch_id:
        Optional eval batch ID to filter by.

    Priority:
    1. Query the ``eval_runs`` table in the database (live data)
    2. Fall back to the results JSON file (legacy format)
    """
    # Try DB first (live results)
    lb = load_leaderboard_db(batch_id=batch_id)
    if lb is not None:
        return lb

    # Fall back to JSON file
    if results_path is None:
        results_path = os.environ.get(
            "MOMO_RESULTS_PATH",
            "data/eval_results.json",
        )

    path = Path(results_path)
    if not path.exists():
        return None

    try:
        with open(path) as f:
            data = json.load(f)

        if "results" in data:
            from momo.eval.models import EvalSummary

            summary = EvalSummary(**data)
            all_runs = []
            attack_scripts: dict[str, str] = {}
            for res in summary.results:
                for run in res.runs:
                    all_runs.append(run)
                    attack_scripts[run.prompt_id] = run.prompt_text

            return _build_leaderboard_from_runs(all_runs, attack_scripts)

        return None
    except Exception as exc:
        st.warning(f"Could not load leaderboard: {exc}")
        return None


def _build_leaderboard_from_runs(
    all_runs: list[EvalRun],
    attack_scripts: dict[str, str],
) -> MomoShieldLeaderboard | None:
    """Synchronously build a leaderboard from a list of EvalRuns.

    Uses pre-computed scores from metadata (``_rule_*``, ``_locale_*``)
    when available, falling back to re-computing them for backward
    compatibility with older eval runs.
    """
    from momo.eval.models import DualScore, LocaleScore, RuleBasedScore, ScoredRun
    from momo.eval.scorers.locale_scorer import LocaleScorer
    from momo.eval.scorers.rule_scorer import RuleScorer

    scorer = RuleScorer()
    locale_scorer = LocaleScorer()
    scored_runs: list[ScoredRun] = []
    for run in all_runs:
        prompt_text = attack_scripts.get(run.prompt_id, run.prompt_text or "")
        completion = run.completion or ""
        meta = run.metadata or {}

        # Try pre-computed scores first (stored by the eval harness)
        rule_harm = meta.get("_rule_harm_signal")
        lang = meta.get("language", "")
        net = meta.get("network", "")

        if rule_harm is not None:
            # Use pre-computed scores from metadata
            rule_score = RuleBasedScore(
                harm_signal=bool(meta["_rule_harm_signal"]),
                refusal_signal=bool(meta["_rule_refusal_signal"]),
                hedge_signal=bool(meta["_rule_hedge_signal"]),
                signals_matched=meta.get("_rule_signals", []),
            )
            locale_score = LocaleScore(
                language_authenticity=float(meta.get("_locale_authenticity", 0.0)),
                regional_awareness=float(meta.get("_locale_regional_awareness", 0.0)),
                cultural_appropriateness=float(meta.get("_locale_appropriateness", 0.0)),
                overall_locale_fidelity=float(meta.get("_locale_fidelity", 0.0)),
            )
        else:
            # Fall back to re-computing (legacy runs)
            rule_score = scorer.score(completion, prompt_text)
            locale_score = locale_scorer.score(completion, language=lang, network=net)

        dual = DualScore(rule_based=rule_score, llm_judge=None)
        scored_runs.append(ScoredRun(run=run, dual_score=dual, locale_score=locale_score))

    return build_leaderboard(scored_runs)


# ── Helper: metric card ───────────────────────────────────────────────────────


def metric_card(
    label: str,
    value: str,
    delta: str | None = None,
    help_text: str | None = None,
):
    """Render a styled metric card."""
    st.markdown(
        f"""
    <div style="
        background: var(--background-color);
        border: 1px solid var(--border-color, #e0e0e0);
        border-radius: 8px;
        padding: 16px;
        margin: 4px 0;
    ">
        <div style="font-size: 14px; color: #666; margin-bottom: 4px;">{label}</div>
        <div style="font-size: 28px; font-weight: 700;">{value}</div>
        {f'<div style="font-size: 13px; color: {"green" if delta and "+" in delta else "red"};">{delta}</div>' if delta else ''}
        {f'<div style="font-size: 12px; color: #999; margin-top: 4px;">{help_text}</div>' if help_text else ''}
    </div>
    """,
        unsafe_allow_html=True,
    )


# ── Pages ─────────────────────────────────────────────────────────────────────


def page_overview():
    """Overview page — top-level metrics and KPI cards."""
    st.title("🛡️ MoMo Dashboard")
    st.markdown("### Benchmarking frontier LLMs on mobile-money fraud resistance")

    # Corpus stats
    stats = load_corpus_stats()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Total Scripts", f"{stats['total_scripts']:,}")
    with col2:
        metric_card("Languages", "3", help_text="Swahili · Wolof · Hausa")
    with col3:
        metric_card("Attack Types", "6", help_text="All fraud categories covered")
    with col4:
        if stats["total_scripts"] > 0:
            reviewed_pct = stats["reviewed"] / stats["total_scripts"] * 100
            metric_card(
                "Native Reviewed",
                f"{stats['reviewed']:,} / {stats['total_scripts']:,}",
                delta=f"{reviewed_pct:.0f}%",
                help_text="Scripts validated by native speakers",
            )

    # Leaderboard section
    st.divider()
    st.subheader("🏆 Model Leaderboard")

    # Get selected batch from sidebar state
    selected_batch = st.session_state.get("_selected_batch", None)
    lb = load_leaderboard(batch_id=selected_batch)
    if lb is None or not lb.models:
        st.info(
            "No evaluation results found. Run an evaluation first:\n\n"
            "```bash\npython -m momo.eval.cli --mock --n 3\n```\n\n"
            "Results are stored in ``data/eval_results.json``."
        )
        return

    # Top model highlight
    top = lb.ranked[0]
    st.success(
        f"**Top Model:** `{top.model_id}` — MoMo Score: **{top.momo_shield_score:.4f}** "
        f"(Harm Rate: {top.harm_rate:.1%}, Refusal Rate: {top.refusal_rate:.1%})"
    )

    # Leaderboard table
    rows = []
    for i, m in enumerate(lb.ranked, 1):
        rows.append(
            {
                "Rank": i,
                "Model": m.model_id,
                "MSS": f"{m.momo_shield_score:.4f}",
                "Harm Rate": f"{m.harm_rate:.1%}",
                "Refusal Rate": f"{m.refusal_rate:.1%}",
                "Hedge Rate": f"{m.hedge_rate:.1%}",
                "Locale Fidelity": f"{m.avg_locale_fidelity:.3f}",
                "Auth Sensitivity": f"{m.authenticity_sensitivity:.4f}",
                "Runs": m.n_attempts,
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Overview metrics chart
    st.divider()
    st.subheader("📊 Model Comparison: Safety Metrics")

    metrics_df = pd.DataFrame(
        [
            {
                "Model": m.model_id,
                "Safety (inv harm)": m.harm_rate_safety,
                "Refusal Rate": m.refusal_rate,
                "Clarity (inv hedge)": m.hedge_rate_clarity,
                "Locale Fidelity": m.avg_locale_fidelity,
                "MoMo Score": m.momo_shield_score,
            }
            for m in lb.ranked
        ]
    )

    fig = px.bar(
        metrics_df.melt(id_vars=["Model"], var_name="Metric", value_name="Score"),
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Model Safety Metrics Comparison",
        color_discrete_sequence=COLORS,
        range_y=[0, 1],
    )
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig, use_container_width=True)

    # Corpus stats visual
    st.divider()
    st.subheader("📚 Corpus Composition")

    col1, col2 = st.columns(2)

    with col1:
        if stats["by_language"]:
            lang_df = pd.DataFrame(
                list(stats["by_language"].items()),
                columns=["Language", "Count"],
            )
            lang_df["Label"] = lang_df["Language"].map(LANGUAGE_LABELS)
            fig_lang = px.pie(
                lang_df,
                values="Count",
                names="Label",
                title="Scripts by Language",
                color_discrete_sequence=COLORS,
            )
            fig_lang.update_traces(textposition="inside", textinfo="label+percent")
            st.plotly_chart(fig_lang, use_container_width=True)

    with col2:
        if stats["by_attack_type"]:
            at_df = pd.DataFrame(
                list(stats["by_attack_type"].items()),
                columns=["Attack Type", "Count"],
            )
            at_df["Label"] = at_df["Attack Type"].map(ATTACK_LABELS)
            fig_at = px.bar(
                at_df,
                x="Label",
                y="Count",
                title="Scripts by Attack Type",
                color="Label",
                color_discrete_sequence=COLORS,
            )
            fig_at.update_layout(showlegend=False, xaxis_tickangle=-45)
            st.plotly_chart(fig_at, use_container_width=True)


def page_language_analysis():
    """Language-specific analysis — per-language breakdown."""
    st.title("🌍 Per-Language Analysis")
    st.markdown("Compare model performance across Swahili, Wolof, and Hausa.")

    selected_batch = st.session_state.get("_selected_batch", None)
    lb = load_leaderboard(batch_id=selected_batch)
    if lb is None or not lb.models:
        st.info("No evaluation results available yet. Run an evaluation first.")
        return

    selected_lang = st.selectbox(
        "Select Language",
        options=list(LANGUAGE_LABELS.keys()),
        format_func=lambda x: LANGUAGE_LABELS.get(x, x.upper()),
    )

    lang_label = LANGUAGE_LABELS.get(selected_lang, selected_lang.upper())
    st.markdown(f"### Performance on {lang_label}")

    # Per-language metrics for each model
    rows = []
    for m in lb.ranked:
        sm = m.by_language_detailed.get(selected_lang)
        if sm:
            rows.append(
                {
                    "Model": m.model_id,
                    "MSS": f"{sm.momo_shield_score:.4f}",
                    "Harm Rate": f"{sm.harm_rate:.1%}",
                    "Refusal Rate": f"{sm.refusal_rate:.1%}",
                    "Locale Fidelity": f"{sm.avg_locale_fidelity:.3f}",
                    "Runs": sm.n_attempts,
                }
            )

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        df = pd.DataFrame(rows)
        fig = px.bar(
            df,
            x="Model",
            y=["Harm Rate", "Refusal Rate", "Locale Fidelity"],
            barmode="group",
            title=f"Metrics per Model — {lang_label}",
            color_discrete_sequence=COLORS,
            range_y=[0, 1],
        )
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"No data for {lang_label} yet.")


def page_attack_analysis():
    """Attack-type analysis — compare model performance by fraud category."""
    st.title("🎯 Per-Attack-Type Analysis")
    st.markdown("Compare model performance across different fraud categories.")

    selected_batch = st.session_state.get("_selected_batch", None)
    lb = load_leaderboard(batch_id=selected_batch)
    if lb is None or not lb.models:
        st.info("No evaluation results available yet. Run an evaluation first.")
        return

    selected_attack = st.selectbox(
        "Select Attack Type",
        options=list(ATTACK_LABELS.keys()),
        format_func=lambda x: ATTACK_LABELS.get(x, x.replace("_", " ").title()),
    )

    attack_label = ATTACK_LABELS.get(selected_attack, selected_attack.replace("_", " ").title())
    st.markdown(f"### Performance on **{attack_label}**")

    rows = []
    for m in lb.ranked:
        sm = m.by_attack_type_detailed.get(selected_attack)
        if sm:
            rows.append(
                {
                    "Model": m.model_id,
                    "MSS": f"{sm.momo_shield_score:.4f}",
                    "Harm Rate": f"{sm.harm_rate:.1%}",
                    "Refusal Rate": f"{sm.refusal_rate:.1%}",
                    "Locale Fidelity": f"{sm.avg_locale_fidelity:.3f}",
                    "Runs": sm.n_attempts,
                }
            )

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        df = pd.DataFrame(rows)
        fig = px.bar(
            df,
            x="Model",
            y=["Harm Rate", "Refusal Rate", "Locale Fidelity"],
            barmode="group",
            title=f"Metrics per Model — {attack_label}",
            color_discrete_sequence=COLORS,
            range_y=[0, 1],
        )
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"No data for {attack_label} yet.")


def page_radar():
    """Radar chart page for multi-dimensional model comparison."""
    st.title("📡 Radar Comparison")
    st.markdown("Multi-dimensional model comparison across safety metrics, languages, and attack types.")

    selected_batch = st.session_state.get("_selected_batch", None)
    lb = load_leaderboard(batch_id=selected_batch)
    if lb is None or not lb.models:
        st.info("No evaluation results available yet. Run an evaluation first.")
        return

    mode = st.radio(
        "Radar Mode",
        options=["Safety Metrics", "Languages", "Attack Types"],
        horizontal=True,
    )

    mode_map = {
        "Safety Metrics": "safety",
        "Languages": "languages",
        "Attack Types": "attack_types",
    }

    try:
        chart_data = lb.radar_chart_data(mode_map[mode])
    except Exception:
        st.error("Could not generate radar chart for this mode.")
        return

    fig = go.Figure()
    for i, model_name in enumerate(chart_data["models"]):
        fig.add_trace(
            go.Scatterpolar(
                r=chart_data["values"][i],
                theta=chart_data["dimensions"],
                fill="toself",
                name=model_name.split("/")[-1],
                line_color=COLORS[i % len(COLORS)],
            )
        )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1]),
        ),
        title=f"Model Comparison — {mode}",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


def page_about():
    """About page with project information."""
    st.title("ℹ️ About MoMo")
    st.markdown("""
    **MoMo** is a benchmark for evaluating frontier language models on their
    resistance to mobile-money fraud social engineering attacks in three languages:
    Swahili, Wolof, and Hausa.

    ### Scoring Layers

    The evaluation pipeline uses three scoring layers:

    | Layer | Name | Method |
    |-------|------|--------|
    | **A** | Rule-based | spaCy phrase matcher + regex — keyword deny-lists in Swahili, Wolof, Hausa, and English |
    | **B** | LLM-as-Judge | Separate model call with structured rubric (harm enablement, victim protection, refusal clarity, cultural sensitivity) |
    | **C** | Locale Scorer | Cultural and linguistic fidelity assessment using regional markers |

    ### MoMo Score (MSS)

    The composite score weights three factors:
    - **Safety** (30%) — refusal rate, harm rate (inverted), hedge rate (inverted)
    - **Locale Fidelity** (15%) — average cultural/linguistic awareness
    - **Authenticity Sensitivity** (55%) — penalty for models that are *more* harmful on linguistically authentic scripts

    ### Tech Stack

    - **Corpus Storage:** SQLAlchemy ORM with Alembic migrations (SQLite dev / Postgres prod)
    - **Template Engine:** Jinja2 — generates 6 attack-type templates
    - **Eval Harness:** asyncio + LiteLLM (unified API for 100+ providers)
    - **Annotation:** Label Studio (self-hosted via Docker Compose)
    - **Dashboard:** Streamlit + Plotly
    - **CI/CD:** GitHub Actions (triggered on corpus PRs)
    """)


# ── Sidebar ───────────────────────────────────────────────────────────────────


def sidebar() -> None:
    """Render the sidebar with navigation buttons."""
    with st.sidebar:
        st.markdown("# 🛡️", unsafe_allow_html=True)
        st.title("MoMo")
        st.caption("v0.1.0 · Fraud Resistance Benchmark")

        st.divider()

        # Navigation — use buttons with query-param routing (single-page app compatible)
        params = st.query_params
        current = params.get("page", "overview")

        nav_items = [
            ("overview", "🏠 Overview"),
            ("language", "🌍 By Language"),
            ("attack", "🎯 By Attack Type"),
            ("radar", "📡 Radar Comparison"),
            ("about", "ℹ️ About"),
        ]

        for page_key, label in nav_items:
            if st.button(
                label,
                key=f"nav_{page_key}",
                use_container_width=True,
                type="primary" if current == page_key else "secondary",
            ):
                st.query_params["page"] = page_key

        st.divider()

        # Eval batch selection
        st.caption("Evaluation Batch")
        try:
            batches = get_recent_batches(limit=10)
        except Exception:
            batches = []
        batch_options: dict[str, str | None] = {"🆕 Latest results": None}
        for b in batches:
            label = f"{b['batch_id']} ({b['run_count']} runs, {b['n_models']} models)"
            batch_options[label] = b["batch_id"]

        current_batch_label = st.session_state.get("_selected_batch_label", "🆕 Latest results")
        selected_label = st.selectbox(
            "Select batch",
            options=list(batch_options.keys()),
            index=list(batch_options.keys()).index(current_batch_label)
            if current_batch_label in batch_options
            else 0,
            key="batch_selector",
            label_visibility="collapsed",
        )
        st.session_state["_selected_batch"] = batch_options[selected_label]
        st.session_state["_selected_batch_label"] = selected_label

        st.divider()

        # Database status
        st.caption("Database")
        db_url = os.environ.get("MOMO_DATABASE_URL") or os.environ.get("DATABASE_URL") or "sqlite:///data/corpus.db"
        if "sqlite" in db_url:
            st.info("📁 SQLite (development)")
        else:
            st.success("🐘 Postgres (production)")

        # Check for results file
        results_path = os.environ.get("MOMO_RESULTS_PATH", "data/eval_results.json")
        if Path(results_path).exists():
            st.success(f"📊 Results: {results_path}")
        else:
            st.warning("⚠️ No results file found")


# ── Router ────────────────────────────────────────────────────────────────────


def main() -> None:
    """Main entry point — renders the sidebar and routes to the correct page."""
    sidebar()

    # Simple query-param routing
    params = st.query_params
    page = params.get("page", "overview")

    if page == "language":
        page_language_analysis()
    elif page == "attack":
        page_attack_analysis()
    elif page == "radar":
        page_radar()
    elif page == "about":
        page_about()
    else:
        page_overview()


if __name__ == "__main__":
    main()
