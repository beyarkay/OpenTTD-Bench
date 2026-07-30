"""Static HTML reporting: per-run reports, and a cross-run dashboard/leaderboard."""

from __future__ import annotations

from .build import build, build_leaderboard, load_submission, render_dashboard
from .report import render_run_report

__all__ = [
    "build",
    "build_leaderboard",
    "load_submission",
    "render_dashboard",
    "render_run_report",
]
