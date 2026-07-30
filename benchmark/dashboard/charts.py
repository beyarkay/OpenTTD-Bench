"""Interactive charts, drawn by Plotly.

A report is read by someone trying to work out what happened in an episode, and
that means asking questions of the data: what was cash doing around turn 12, why
does this seed diverge here, what are these three lines worth at the same moment.
Answering those needs zoom, pan, autoscale and a hover readout that covers every
series at once -- which is why this is Plotly and not something hand-rolled, and
not Chart.js either. Chart.js gave a per-point tooltip and no zoom at all.

``benchmark/dashboard/vendor/plotly-basic.min.js`` is committed to the repository
(Plotly 2.35.2 basic bundle, MIT, 1.1MB -- scatter and bar only, a third of the
full distribution). It is inlined into every report, so nothing is fetched at view
time and the report is still one file that opens from disk.

This does not weaken the no-third-party-dependency rule: that rule is about the
*Python package*, which still imports and runs with nothing installed. A vendored
static asset is data the reporting layer emits, not a dependency it imports.

Plotly draws to SVG and cannot read CSS custom properties, so theme colours are
resolved in the browser and reapplied when the viewer flips theme.
"""

from __future__ import annotations

import html
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

#: Categorical series colours, chosen to stay distinguishable in both themes and
#: under the common forms of colour-vision deficiency. Marker symbol varies with
#: the series index too, so colour is never the only channel.
SERIES_COLOURS: tuple[str, ...] = (
    "#3d7dd6",  # blue
    "#d97a2b",  # orange
    "#2e8b6f",  # teal
    "#9a5bb5",  # purple
    "#c2483f",  # red
    "#7a7f45",  # olive
)

MARKERS: tuple[str, ...] = ("circle", "square", "triangle-up", "diamond", "star", "cross")

_VENDOR = Path(__file__).resolve().parent / "vendor" / "plotly-basic.min.js"

#: Counter for plot element ids. A report holds several charts and each needs a
#: unique handle; deriving it from a counter keeps the output deterministic,
#: which matters because these bytes are compared across runs.
_chart_index = 0


def reset_chart_ids() -> None:
    """Restart plot numbering, so a rendered report is byte-stable."""
    global _chart_index
    _chart_index = 0


def _escape(text: object) -> str:
    return html.escape(str(text), quote=True)


def _next_id() -> str:
    global _chart_index
    _chart_index += 1
    return f"plot-{_chart_index}"


@lru_cache(maxsize=1)
def _library_source() -> str | None:
    """The vendored library, read once.

    It is a megabyte, and a dashboard build renders a report per run; re-reading
    it for each one is measurable and buys nothing.
    """
    try:
        return _VENDOR.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - only if the vendored file is missing
        return None


def chart_library_tag() -> str:
    """Plotly itself, inlined, plus the theme glue and draw loop.

    The theme block is the part worth reading. Plotly renders to SVG with colours
    baked into the layout, so it cannot inherit from CSS the way the rest of the
    report does: text, grid and axis colours are read out of the stylesheet in
    JavaScript and pushed into every plot. They are re-read and every plot
    relaid-out when the viewer changes theme, otherwise a report opened in light
    mode keeps light gridlines after a switch to dark and becomes unreadable.
    """
    library = _library_source()
    if library is None:  # pragma: no cover - only if the vendored file is missing
        return (
            "<!-- Plotly is missing from benchmark/dashboard/vendor; "
            "charts will not render -->"
        )

    glue = """
(function () {
  window.benchCharts = [];
  function css(name, fallback) {
    var value = getComputedStyle(document.documentElement).getPropertyValue(name);
    return (value || '').trim() || fallback;
  }
  function theme() {
    return {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: {color: css('--text-muted', '#6b6560'), size: 12},
      xaxis: {gridcolor: css('--grid', '#e8e4dd'), zerolinecolor: css('--border', '#ddd8d0')},
      yaxis: {gridcolor: css('--grid', '#e8e4dd'), zerolinecolor: css('--border', '#ddd8d0')},
      title: {font: {color: css('--text', '#22201d'), size: 14}},
      legend: {font: {color: css('--text-muted', '#6b6560')}},
      hoverlabel: {
        bgcolor: css('--surface', '#ffffff'),
        bordercolor: css('--border', '#ddd8d0'),
        font: {color: css('--text', '#22201d')},
      },
    };
  }
  window.benchApplyTheme = function () {
    var update = theme();
    document.querySelectorAll('.js-plotly-plot').forEach(function (node) {
      Plotly.relayout(node, {
        'paper_bgcolor': update.paper_bgcolor,
        'plot_bgcolor': update.plot_bgcolor,
        'font.color': update.font.color,
        'xaxis.gridcolor': update.xaxis.gridcolor,
        'xaxis.zerolinecolor': update.xaxis.zerolinecolor,
        'yaxis.gridcolor': update.yaxis.gridcolor,
        'yaxis.zerolinecolor': update.yaxis.zerolinecolor,
        'title.font.color': update.title.font.color,
        'legend.font.color': update.legend.font.color,
        'hoverlabel.bgcolor': update.hoverlabel.bgcolor,
        'hoverlabel.bordercolor': update.hoverlabel.bordercolor,
        'hoverlabel.font.color': update.hoverlabel.font.color,
      });
    });
  };
  window.benchDraw = function (id, traces, layout, config) {
    var base = theme();
    layout.paper_bgcolor = base.paper_bgcolor;
    layout.plot_bgcolor = base.plot_bgcolor;
    layout.font = base.font;
    layout.hoverlabel = base.hoverlabel;
    layout.xaxis = Object.assign({}, base.xaxis, layout.xaxis || {});
    layout.yaxis = Object.assign({}, base.yaxis, layout.yaxis || {});
    if (layout.title) { layout.title.font = base.title.font; }
    if (layout.legend) { layout.legend.font = base.legend.font; }
    Plotly.newPlot(id, traces, layout, config);
  };
  document.addEventListener('DOMContentLoaded', function () {
    window.benchCharts.forEach(function (draw) { draw(); });
  });
  // The viewer's theme toggle stamps data-theme on <html>; the OS preference
  // arrives as a media query. Both have to repaint the plots.
  new MutationObserver(window.benchApplyTheme).observe(document.documentElement, {
    attributes: true, attributeFilter: ['data-theme'],
  });
  if (window.matchMedia) {
    window.matchMedia('(prefers-color-scheme: dark)')
      .addEventListener('change', window.benchApplyTheme);
  }
})();
"""
    return f"<script>{library}</script><script>{glue}</script>"


#: Modebar buttons that do nothing useful for these charts. Select and lasso are
#: for picking points out of a scatter, which nothing downstream consumes. Zoom,
#: pan, autoscale, reset and download all stay, because they are the reason a
#: reader would reach for the modebar at all.
_STRIP_BUTTONS = ["select2d", "lasso2d"]


def _config(filename: str) -> dict[str, Any]:
    return {
        "responsive": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": _STRIP_BUTTONS,
        "toImageButtonOptions": {"format": "png", "filename": filename, "scale": 2},
        "scrollZoom": False,  # or the page cannot be scrolled past a chart
    }


def _plot(traces: list[dict[str, Any]], layout: dict[str, Any], *, height: int) -> str:
    element = _next_id()
    payload = json.dumps(
        {"traces": traces, "layout": layout, "config": _config(element)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return (
        f'<div class="chart-box" id="{element}" style="height:{height}px"></div>'
        "<script>window.benchCharts.push(function(){"
        f"var spec={payload};"
        f"window.benchDraw({json.dumps(element)},spec.traces,spec.layout,spec.config);"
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
    money: bool = False,
    height: int = 340,
    **_ignored: Any,
) -> str:
    """A multi-series line chart you can interrogate.

    Drag to zoom into a range, double-click to reset, and hover anywhere to get
    every series at that turn at once (``hovermode: 'x unified'``) -- because the
    question at turn 30 is what everything was doing, not what one line was.
    Clicking a legend entry isolates a series; double-clicking it shows only that
    one.
    """
    data = [(name, [float(value) for value in values]) for name, values in series if values]
    if not data:
        return _empty(title)

    longest = max(len(values) for _, values in data)
    axis = list(labels) if labels is not None else list(range(1, longest + 1))

    traces = [
        {
            "type": "scatter",
            "mode": "lines+markers",
            "name": name,
            "x": axis[: len(values)],
            "y": values,
            "line": {"color": SERIES_COLOURS[index % len(SERIES_COLOURS)], "width": 2},
            "marker": {
                "symbol": MARKERS[index % len(MARKERS)],
                "size": 6,
                "color": SERIES_COLOURS[index % len(SERIES_COLOURS)],
            },
            "hovertemplate": ("£%{y:,.0f}<extra>%{fullData.name}</extra>" if money
                              else "%{y:,.4~f}<extra>%{fullData.name}</extra>"),
        }
        for index, (name, values) in enumerate(data)
    ]

    layout: dict[str, Any] = {
        "height": height,
        "margin": {"l": 70, "r": 24, "t": 44 if title else 16, "b": 48},
        "hovermode": "x unified",
        "dragmode": "zoom",
        "showlegend": True,
        "legend": {"orientation": "h", "y": -0.22, "x": 0},
        "xaxis": {
            "title": {"text": x_label} if x_label else None,
            "automargin": True,
            # Turn numbers are integers; letting Plotly pick 2.5 would be a lie
            # about when anything happened.
            "tickmode": "auto",
            "nticks": min(len(axis), 12),
        },
        "yaxis": {
            "title": {"text": y_label} if y_label else None,
            "automargin": True,
            "tickformat": ",.0f" if money else "~g",
            "tickprefix": "£" if money else "",
            # Money and counts both read better against zero than against a
            # zoomed-in band that exaggerates noise.
            "rangemode": "tozero" if not any(v < 0 for _, vs in data for v in vs) else "normal",
        },
    }
    if title:
        layout["title"] = {"text": title, "x": 0, "xanchor": "left"}
    return _plot(traces, layout, height=height)


def bar_chart(
    items: Sequence[tuple[str, float]],
    *,
    title: str = "",
    x_label: str = "",
    money: bool = True,
    error_bars: Sequence[tuple[float, float]] | None = None,
    height: int = 0,
    **_ignored: Any,
) -> str:
    """A horizontal bar chart, one bar per label, with optional 95% intervals."""
    rows = [(str(name), float(value)) for name, value in items]
    if not rows:
        return _empty(title)

    trace: dict[str, Any] = {
        "type": "bar",
        "orientation": "h",
        "x": [value for _, value in rows],
        "y": [name for name, _ in rows],
        "marker": {"color": SERIES_COLOURS[0]},
        "hovertemplate": ("£%{x:,.0f}<extra>%{y}</extra>" if money
                          else "%{x:,.4~f}<extra>%{y}</extra>"),
    }
    if error_bars:
        # Asymmetric, because a confidence interval is not required to be
        # symmetric about the mean and drawing it as if it were would misstate it.
        trace["error_x"] = {
            "type": "data",
            "symmetric": False,
            "array": [high - value for (_, value), (_, high) in zip(rows, error_bars)],
            "arrayminus": [value - low for (_, value), (low, _) in zip(rows, error_bars)],
            "thickness": 1.5,
        }

    computed = height or max(160, 34 * len(rows) + 90)
    layout: dict[str, Any] = {
        "height": computed,
        "margin": {"l": 180, "r": 24, "t": 44 if title else 16, "b": 48},
        "hovermode": "closest",
        "dragmode": "zoom",
        "showlegend": False,
        "xaxis": {
            "title": {"text": x_label} if x_label else None,
            "automargin": True,
            "tickformat": ",.0f" if money else "~g",
            "tickprefix": "£" if money else "",
        },
        "yaxis": {"automargin": True, "autorange": "reversed"},
    }
    if title:
        layout["title"] = {"text": title, "x": 0, "xanchor": "left"}
    return _plot([trace], layout, height=computed)


def sparkline(values: Sequence[float], *, width: int = 120, height: int = 26) -> str:
    """A tiny inline trend line, for table cells.

    Stays hand-drawn SVG: it sits inside a table cell, carries no axes, labels or
    interaction, and a Plotly instance per row would cost far more than it
    returns.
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
