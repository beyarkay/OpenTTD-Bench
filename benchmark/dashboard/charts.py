"""Inline SVG charts.

Hand-rolled SVG rather than a plotting library, for the same reason the providers
use raw HTTP: a report has to render from a bare checkout with nothing installed,
and it must not depend on a CDN at view time. Everything here emits a self-contained
``<svg>`` element that inherits colour from CSS custom properties, so light and dark
themes both work without regenerating the chart.
"""

from __future__ import annotations

import html
from typing import Sequence

#: Categorical series colours. Chosen to stay distinguishable in both themes and
#: under the common forms of colour-vision deficiency; series are additionally
#: distinguished by marker shape so colour is never the only channel.
SERIES_COLOURS: tuple[str, ...] = (
    "#3d7dd6",  # blue
    "#d97a2b",  # orange
    "#2e8b6f",  # teal
    "#9a5bb5",  # purple
    "#c2483f",  # red
    "#7a7f45",  # olive
)

MARKERS: tuple[str, ...] = ("circle", "square", "triangle", "diamond", "circle", "square")


def _escape(text: object) -> str:
    return html.escape(str(text), quote=True)


def _nice_bounds(low: float, high: float) -> tuple[float, float]:
    """Pad a range so lines are not flush against the axes."""
    if low == high:
        span = abs(low) * 0.1 or 1.0
        return low - span, high + span
    padding = (high - low) * 0.08
    return low - padding, high + padding


def _format_number(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1_000_000_000:
        return f"{value / 1_000_000_000:.1f}B"
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if magnitude >= 1_000:
        return f"{value / 1_000:.0f}k"
    if magnitude >= 10:
        return f"{value:.0f}"
    if magnitude == 0:
        return "0"
    return f"{value:.2f}"


def line_chart(
    series: Sequence[tuple[str, Sequence[float]]],
    *,
    title: str = "",
    y_label: str = "",
    x_label: str = "turn",
    width: int = 720,
    height: int = 280,
) -> str:
    """A multi-series line chart.

    Series are labelled directly at the end of each line rather than in a separate
    legend, so a reader never has to match a colour swatch to a name.
    """
    series = [(name, list(values)) for name, values in series if values]
    if not series:
        return _empty_chart(title, width, height)

    margin_left, margin_right, margin_top, margin_bottom = 62, 96, 30, 34
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    longest = max(len(values) for _, values in series)
    all_values = [value for _, values in series for value in values]
    low, high = _nice_bounds(min(all_values), max(all_values))
    span = high - low or 1.0

    def x_at(index: int) -> float:
        return margin_left + (index / max(1, longest - 1)) * plot_width

    def y_at(value: float) -> float:
        return margin_top + plot_height - ((value - low) / span) * plot_height

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" class="chart" '
        f'aria-label="{_escape(title or y_label)}" xmlns="http://www.w3.org/2000/svg">'
    ]
    if title:
        parts.append(
            f'<text x="{margin_left}" y="18" class="chart-title">{_escape(title)}</text>'
        )

    # Horizontal gridlines with value labels.
    for step in range(5):
        value = low + span * step / 4
        y = y_at(value)
        parts.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_width}" '
            f'y2="{y:.1f}" class="grid" />'
        )
        parts.append(
            f'<text x="{margin_left - 8}" y="{y + 4:.1f}" class="tick tick-y">'
            f"{_escape(_format_number(value))}</text>"
        )

    # A zero line, when zero is inside the range: crossing it is meaningful for
    # profit and cash.
    if low < 0 < high:
        zero_y = y_at(0.0)
        parts.append(
            f'<line x1="{margin_left}" y1="{zero_y:.1f}" x2="{margin_left + plot_width}" '
            f'y2="{zero_y:.1f}" class="zero-line" />'
        )

    for index, (name, values) in enumerate(series):
        colour = SERIES_COLOURS[index % len(SERIES_COLOURS)]
        points = " ".join(f"{x_at(i):.1f},{y_at(value):.1f}" for i, value in enumerate(values))
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{colour}" '
            f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />'
        )
        end_x, end_y = x_at(len(values) - 1), y_at(values[-1])
        parts.append(_marker(end_x, end_y, colour, MARKERS[index % len(MARKERS)]))
        parts.append(
            f'<text x="{end_x + 10:.1f}" y="{end_y + 4:.1f}" class="series-label" '
            f'fill="{colour}">{_escape(name)}</text>'
        )

    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" '
        f'x2="{margin_left + plot_width}" y2="{margin_top + plot_height}" class="axis" />'
    )
    parts.append(
        f'<text x="{margin_left + plot_width / 2:.0f}" y="{height - 6}" '
        f'class="tick axis-label">{_escape(x_label)}</text>'
    )
    if y_label:
        parts.append(
            f'<text x="14" y="{margin_top + plot_height / 2:.0f}" class="tick axis-label" '
            f'transform="rotate(-90 14 {margin_top + plot_height / 2:.0f})">'
            f"{_escape(y_label)}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _marker(x: float, y: float, colour: str, shape: str) -> str:
    """A shape marker, so series are distinguishable without colour."""
    if shape == "square":
        return f'<rect x="{x - 3:.1f}" y="{y - 3:.1f}" width="6" height="6" fill="{colour}" />'
    if shape == "triangle":
        return (
            f'<polygon points="{x:.1f},{y - 4:.1f} {x + 3.6:.1f},{y + 2.6:.1f} '
            f'{x - 3.6:.1f},{y + 2.6:.1f}" fill="{colour}" />'
        )
    if shape == "diamond":
        return (
            f'<polygon points="{x:.1f},{y - 4:.1f} {x + 4:.1f},{y:.1f} '
            f'{x:.1f},{y + 4:.1f} {x - 4:.1f},{y:.1f}" fill="{colour}" />'
        )
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{colour}" />'


def bar_chart(
    items: Sequence[tuple[str, float]],
    *,
    title: str = "",
    width: int = 720,
    bar_height: int = 26,
    error_bars: Sequence[tuple[float, float]] | None = None,
) -> str:
    """A horizontal bar chart, optionally with 95% confidence intervals.

    Confidence intervals are drawn whenever they are available, because the
    benchmark's rule is that an aggregate is never shown without its spread.
    """
    items = list(items)
    if not items:
        return _empty_chart(title, width, 80)

    margin_left, margin_right, margin_top = 200, 90, 28 if title else 8
    height = margin_top + len(items) * bar_height + 12
    plot_width = width - margin_left - margin_right

    values = [value for _, value in items]
    if error_bars:
        values += [bound for pair in error_bars for bound in pair]
    high = max(values + [0.0])
    low = min(values + [0.0])
    span = (high - low) or 1.0

    def x_at(value: float) -> float:
        return margin_left + ((value - low) / span) * plot_width

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" role="img" class="chart" '
        f'aria-label="{_escape(title)}" xmlns="http://www.w3.org/2000/svg">'
    ]
    if title:
        parts.append(f'<text x="8" y="18" class="chart-title">{_escape(title)}</text>')

    baseline = x_at(max(low, min(0.0, high)))
    for index, (label, value) in enumerate(items):
        y = margin_top + index * bar_height
        colour = SERIES_COLOURS[index % len(SERIES_COLOURS)]
        end = x_at(value)
        left, right = min(baseline, end), max(baseline, end)
        parts.append(
            f'<rect x="{left:.1f}" y="{y + 4:.1f}" width="{max(1.0, right - left):.1f}" '
            f'height="{bar_height - 10}" fill="{colour}" opacity="0.85" rx="2" />'
        )
        parts.append(
            f'<text x="{margin_left - 10}" y="{y + bar_height / 2 + 4:.1f}" '
            f'class="tick tick-y">{_escape(label)}</text>'
        )
        parts.append(
            f'<text x="{right + 8:.1f}" y="{y + bar_height / 2 + 4:.1f}" class="value-label">'
            f"{_escape(_format_number(value))}</text>"
        )
        if error_bars and index < len(error_bars):
            ci_low, ci_high = error_bars[index]
            x_low, x_high = x_at(ci_low), x_at(ci_high)
            centre = y + bar_height / 2
            parts.append(
                f'<line x1="{x_low:.1f}" y1="{centre:.1f}" x2="{x_high:.1f}" '
                f'y2="{centre:.1f}" class="ci" />'
                f'<line x1="{x_low:.1f}" y1="{centre - 5:.1f}" x2="{x_low:.1f}" '
                f'y2="{centre + 5:.1f}" class="ci" />'
                f'<line x1="{x_high:.1f}" y1="{centre - 5:.1f}" x2="{x_high:.1f}" '
                f'y2="{centre + 5:.1f}" class="ci" />'
            )

    parts.append(
        f'<line x1="{baseline:.1f}" y1="{margin_top}" x2="{baseline:.1f}" '
        f'y2="{height - 8}" class="axis" />'
    )
    parts.append("</svg>")
    return "".join(parts)


def sparkline(values: Sequence[float], *, width: int = 120, height: int = 26) -> str:
    """A tiny inline trend line, for table cells."""
    values = list(values)
    if len(values) < 2:
        return ""
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    step = width / (len(values) - 1)
    points = " ".join(
        f"{index * step:.1f},{height - 2 - ((value - low) / span) * (height - 4):.1f}"
        for index, value in enumerate(values)
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" class="sparkline" role="img" '
        f'aria-label="trend" xmlns="http://www.w3.org/2000/svg">'
        f'<polyline points="{points}" fill="none" stroke="currentColor" stroke-width="1.5" />'
        f"</svg>"
    )


def _empty_chart(title: str, width: int, height: int) -> str:
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" class="chart" '
        f'aria-label="{_escape(title)} (no data)" xmlns="http://www.w3.org/2000/svg">'
        f'<text x="{width / 2:.0f}" y="{height / 2:.0f}" text-anchor="middle" '
        f'class="tick">no data</text></svg>'
    )
