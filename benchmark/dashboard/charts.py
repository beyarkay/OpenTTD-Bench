"""Interactive charts, drawn by Chart.js.

These were hand-rolled SVG, on the reasoning that a report must render from a bare
checkout with nothing installed and must not fetch anything at view time. Both
constraints are real and still hold -- but they argue for *vendoring* a library,
not for writing one. Static SVG could not do hover readouts, could not let a
reader isolate one series from a crowded chart, and every feature it grew was a
feature Chart.js already had, tested.

So ``benchmark/dashboard/vendor/chart.umd.min.js`` is committed to the repository
(Chart.js 4.4.1, MIT) and inlined into every report. Nothing is fetched at view
time, and the report is still one self-contained file that opens from disk.

This does not weaken the no-third-party-dependency rule: that rule is about the
*Python package*, which still imports and runs with nothing installed. A vendored
static asset is data the reporting layer emits, not a dependency it imports.

Colours come from the palette below rather than from CSS custom properties,
because Chart.js draws to a canvas and cannot read them. Theme-dependent
chrome -- grid lines, tick labels, tooltip surfaces -- is resolved at render time
in the browser and re-resolved when the viewer flips theme.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Sequence

#: Categorical series colours, chosen to stay distinguishable in both themes and
#: under the common forms of colour-vision deficiency. Point style varies with
#: the series index too, so colour is never the only channel.
SERIES_COLOURS: tuple[str, ...] = (
    "#3d7dd6",  # blue
    "#d97a2b",  # orange
    "#2e8b6f",  # teal
    "#9a5bb5",  # purple
    "#c2483f",  # red
    "#7a7f45",  # olive
)

POINT_STYLES: tuple[str, ...] = ("circle", "rect", "triangle", "rectRot", "star", "cross")

_VENDOR = Path(__file__).resolve().parent / "vendor" / "chart.umd.min.js"

#: Counter for canvas element ids. A report holds several charts and each needs a
#: unique handle; deriving it from a counter keeps the output deterministic, which
#: matters because these bytes are compared across runs.
_chart_index = 0


def reset_chart_ids() -> None:
    """Restart canvas numbering, so a rendered report is byte-stable."""
    global _chart_index
    _chart_index = 0


def _escape(text: object) -> str:
    return html.escape(str(text), quote=True)


def _next_id() -> str:
    global _chart_index
    _chart_index += 1
    return f"chart-{_chart_index}"


def chart_library_tag() -> str:
    """Chart.js itself, inlined, plus the theme glue it needs.

    The theme block is the part worth reading. Chart.js paints to a canvas, so it
    cannot inherit colours from CSS the way the rest of the report does: axis and
    grid colours have to be read out of the stylesheet in JavaScript and pushed
    into every chart. They are re-read and every chart updated when the viewer
    changes theme, otherwise a report opened in light mode keeps light grid lines
    after a switch to dark and becomes unreadable.
    """
    try:
        library = _VENDOR.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - only if the vendored file is missing
        return (
            "<!-- Chart.js is missing from benchmark/dashboard/vendor; "
            "charts will not render -->"
        )

    glue = """
(function () {
  function css(name, fallback) {
    var value = getComputedStyle(document.documentElement).getPropertyValue(name);
    return (value || '').trim() || fallback;
  }
  function applyTheme() {
    if (typeof Chart === 'undefined') return;
    Chart.defaults.color = css('--text-muted', '#6b6560');
    Chart.defaults.borderColor = css('--grid', '#e8e4dd');
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Object.values(Chart.instances || {}).forEach(function (chart) { chart.update('none'); });
  }
  window.benchCharts = [];
  window.benchApplyTheme = applyTheme;
  document.addEventListener('DOMContentLoaded', function () {
    applyTheme();
    window.benchCharts.forEach(function (make) { make(); });
    applyTheme();
  });
  // The viewer's theme toggle stamps data-theme on <html>; the OS preference
  // arrives as a media query. Both have to repaint the canvases.
  new MutationObserver(applyTheme).observe(document.documentElement, {
    attributes: true, attributeFilter: ['data-theme'],
  });
  if (window.matchMedia) {
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', applyTheme);
  }
})();
"""
    return f"<script>{library}</script><script>{glue}</script>"


def _canvas(config: dict[str, Any], *, height: int) -> str:
    """A canvas plus the script that draws into it."""
    element = _next_id()
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return (
        f'<div class="chart-box" style="height:{height}px">'
        f'<canvas id="{element}"></canvas></div>'
        "<script>window.benchCharts.push(function(){"
        f"new Chart(document.getElementById({json.dumps(element)}), {payload});"
        "});</script>"
    )


def _empty(title: str) -> str:
    return f'<p class="muted small">{_escape(title or "chart")}: no data</p>'


def line_chart(
    series: Sequence[tuple[str, Sequence[float]]],
    *,
    title: str = "",
    y_label: str = "",
    x_label: str = "turn",
    labels: Sequence[Any] | None = None,
    height: int = 300,
    **_ignored: Any,
) -> str:
    """A multi-series line chart with hover readouts and a clickable legend.

    Clicking a legend entry hides that series, which is the difference between a
    chart with six lines on it and a chart you can actually read. Hovering shows
    every series at that turn at once (``mode: index``), because the question a
    reader has at turn 30 is what everything was doing, not what one line was.
    """
    data = [(name, [float(value) for value in values]) for name, values in series if values]
    if not data:
        return _empty(title)

    longest = max(len(values) for _, values in data)
    axis_labels = list(labels) if labels is not None else list(range(1, longest + 1))

    datasets = [
        {
            "label": name,
            "data": values,
            "borderColor": SERIES_COLOURS[index % len(SERIES_COLOURS)],
            "backgroundColor": SERIES_COLOURS[index % len(SERIES_COLOURS)],
            "pointStyle": POINT_STYLES[index % len(POINT_STYLES)],
            "borderWidth": 2,
            "pointRadius": 2,
            "pointHoverRadius": 5,
            "tension": 0.15,
            "spanGaps": True,
        }
        for index, (name, values) in enumerate(data)
    ]

    config = {
        "type": "line",
        "data": {"labels": axis_labels, "datasets": datasets},
        "options": {
            "responsive": True,
            "maintainAspectRatio": False,
            "interaction": {"mode": "index", "intersect": False},
            "plugins": {
                "title": {"display": bool(title), "text": title, "font": {"size": 13}},
                "legend": {"position": "bottom", "labels": {"usePointStyle": True, "boxWidth": 8}},
                "tooltip": {"usePointStyle": True},
            },
            "scales": {
                "x": {"title": {"display": bool(x_label), "text": x_label}},
                "y": {"title": {"display": bool(y_label), "text": y_label}},
            },
        },
    }
    return _canvas(config, height=height)


def bar_chart(
    items: Sequence[tuple[str, float]],
    *,
    title: str = "",
    x_label: str = "",
    height: int = 0,
    **_ignored: Any,
) -> str:
    """A horizontal bar chart, one bar per label."""
    rows = [(str(name), float(value)) for name, value in items]
    if not rows:
        return _empty(title)

    config = {
        "type": "bar",
        "data": {
            "labels": [name for name, _ in rows],
            "datasets": [
                {
                    "label": title or "value",
                    "data": [value for _, value in rows],
                    "backgroundColor": SERIES_COLOURS[0],
                    "borderRadius": 2,
                }
            ],
        },
        "options": {
            "indexAxis": "y",
            "responsive": True,
            "maintainAspectRatio": False,
            "plugins": {
                "title": {"display": bool(title), "text": title, "font": {"size": 13}},
                "legend": {"display": False},
            },
            "scales": {"x": {"title": {"display": bool(x_label), "text": x_label}}},
        },
    }
    # Enough room per bar to stay legible as the number of episodes grows.
    return _canvas(config, height=height or max(120, 34 * len(rows) + 60))


def sparkline(values: Sequence[float], *, width: int = 120, height: int = 26) -> str:
    """A tiny inline trend line, for table cells.

    Stays hand-drawn SVG: it sits inside a table cell, carries no axes, labels or
    interaction, and a canvas per row would cost far more than it returns.
    """
    numbers = [float(value) for value in values]
    if len(numbers) < 2:
        return ""
    low, high = min(numbers), max(numbers)
    span = (high - low) or 1.0
    step = width / (len(numbers) - 1)
    points = " ".join(
        f"{index * step:.1f},{height - ((value - low) / span) * (height - 4) - 2:.1f}"
        for index, value in enumerate(numbers)
    )
    return (
        f'<svg class="sparkline" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
        f'role="img" aria-label="trend">'
        f'<polyline points="{points}" fill="none" stroke="currentColor" stroke-width="1.5" />'
        "</svg>"
    )
