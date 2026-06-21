"""MoMo evaluation dashboard — Streamlit application.

Provides a live dashboard for visualising evaluation results from the database,
including model leaderboards, per-dimension breakdowns, radar charts, and
drill-down analysis by language, attack type, and network.

Run with::

    streamlit run momo/dashboard/app.py

Or::

    python -m streamlit run momo/dashboard/app.py
"""

from momo.dashboard.app import main

__all__ = ["main"]
