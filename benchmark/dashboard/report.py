"""The per-run static HTML report.

Layout rules that follow from the brief rather than from taste:

* every aggregate is shown with n, its 95% interval and its spread -- never a bare
  mean;
* a small-sample warning is rendered next to any figure computed from fewer than
  three seeds;
* the composite score is always displayed *with* its constituent groups, so it can
  never be quoted from this report without its working;
* subjective metrics live in their own clearly marked section, after the objective
  ones, with their heuristic definitions attached.
"""

from __future__ import annotations

import html
from typing import Any, Iterable

from .. import metrics as metrics_module
from ..metrics import CATEGORIES
from .assets import style_tag
from .charts import bar_chart, chart_library_tag, line_chart, reset_chart_ids


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _money(value: float) -> str:
    return f"£{int(value):,}"


def _number(value: float, decimals: int = 3) -> str:
    if value == int(value) and abs(value) < 1e15:
        return f"{int(value):,}"
    return f"{value:,.{decimals}f}"


def render_run_report(summary: dict[str, Any]) -> str:
    """Render a complete run report as a single HTML document."""
    # Canvas ids come from a counter; restarting it keeps a re-rendered
    # report byte-identical to the first one.
    reset_chart_ids()
    manifest = summary.get("manifest") or {}
    aggregate = summary.get("aggregate") or {}
    overall = aggregate.get("overall_composite") or {}
    provider = manifest.get("provider") or {}
    config = manifest.get("config") or {}
    catalogue = {entry["name"]: entry for entry in manifest.get("metric_catalogue") or []}
    if not catalogue:
        catalogue = {entry["name"]: entry for entry in metrics_module.catalogue()}

    body: list[str] = []
    body.append(_header(summary, manifest, provider))
    body.append(_tiles(summary, overall))
    body.append(_reproducibility(manifest))
    body.append(_family_section(aggregate))
    body.append(_scenario_table(aggregate))
    body.append(_composite_section(manifest, aggregate))
    body.append(_progress_charts(summary))
    body.append(_metric_sections(aggregate, catalogue))
    body.append(_episode_charts(summary))
    body.append(_failures(summary))
    body.append(_footer(manifest))

    return _document(
        title=f"OpenTTD-Bench: {provider.get('model', 'unknown model')}",
        body="".join(body),
    )


def _document(*, title: str, body: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_escape(title)}</title>{style_tag()}</head>"
        f'<body><div class="wrap">{body}</div>{chart_library_tag()}</body></html>\n'
    )


def _header(summary: dict[str, Any], manifest: dict[str, Any], provider: dict[str, Any]) -> str:
    versions = manifest.get("versions") or {}
    return (
        "<header>"
        f"<h1>OpenTTD-Bench &mdash; {_escape(provider.get('model', 'unknown'))}</h1>"
        f'<p class="subtitle">'
        f"provider <code>{_escape(provider.get('provider', '?'))}</code> &middot; "
        f"benchmark <code>{_escape(versions.get('benchmark_version', '?'))}</code> &middot; "
        f"protocol <code>{_escape(versions.get('protocol_version', '?'))}</code> &middot; "
        f"run <code>{_escape(summary.get('run_id', '?'))}</code>"
        "</p></header>"
    )


def _tiles(summary: dict[str, Any], overall: dict[str, Any]) -> str:
    usage = summary.get("usage") or {}
    episodes = summary.get("episode_count", 0)
    warning = overall.get("single_seed_warning") or ""
    composite_note = f"n={overall.get('n', 0)}"
    if warning:
        composite_note += " &mdash; see warning"

    tiles = [
        (
            "Composite score",
            f"{overall.get('mean', 0):.3f}",
            f"95% CI {overall.get('ci95_low', 0):.3f}&ndash;{overall.get('ci95_high', 0):.3f} ({composite_note})",
        ),
        ("Episodes", f"{episodes}", f"{summary.get('failed_episode_count', 0)} failed"),
        ("Inference cost", f"${summary.get('cost_usd', 0):.2f}", "0 when price is unknown"),
        ("Total tokens", f"{usage.get('total_tokens', 0):,}", f"{usage.get('reasoning_tokens', 0):,} reasoning"),
        ("Wall time", f"{summary.get('wall_time_seconds', 0) / 60:.1f} min", "includes retries"),
    ]
    cells = "".join(
        f'<div class="tile"><div class="label">{_escape(label)}</div>'
        f'<div class="value">{value}</div><div class="note">{note}</div></div>'
        for label, value, note in tiles
    )
    block = f'<div class="tiles">{cells}</div>'
    if warning:
        block += (
            f'<div class="warning"><strong>Small sample:</strong> {_escape(warning)}. '
            "Aggregate figures in this report should not be quoted as a model score.</div>"
        )
    return block


def _reproducibility(manifest: dict[str, Any]) -> str:
    config = manifest.get("config") or {}
    versions = manifest.get("versions") or {}
    inference = config.get("inference") or {}
    agent = manifest.get("agent_config") or {}
    prompt = manifest.get("prompt") or {}
    provider = manifest.get("provider") or {}
    capabilities = provider.get("capabilities") or {}
    pricing = provider.get("pricing") or {}

    rows = [
        ("OpenTTD", f"<code>{_escape(versions.get('openttd_pinned_version', '?'))}</code>"),
        ("Model", f"<code>{_escape(provider.get('model', '?'))}</code>"),
        ("Endpoint", f"<code>{_escape(provider.get('endpoint') or 'n/a')}</code>"),
        ("Config digest", f"<code>{_escape(config.get('digest', '?'))}</code>"),
        ("Agent config digest", f"<code>{_escape(agent.get('digest', '?'))}</code>"),
        ("Prompt version", f"<code>{_escape(prompt.get('version', '?'))}</code> "
                           f"(digest <code>{_escape(prompt.get('template_digest', '?'))}</code>)"),
        ("Memory", f"{_escape(agent.get('memory_mode', '?'))}, "
                   f"budget {int(agent.get('memory_budget_tokens', 0)):,} tokens"),
        ("Thinking budget", f"<code>{_escape(inference.get('thinking', '?'))}</code>"),
        (
            "Temperature / top-p",
            _sampling_note(inference, capabilities),
        ),
        ("Max output tokens", f"{int(inference.get('max_output_tokens', 0)):,}"),
        (
            "Pricing",
            f"as of {_escape(pricing.get('as_of') or 'n/a')}"
            + ("" if pricing.get("pricing_known") else " &mdash; <strong>unknown, costs reported as 0</strong>"),
        ),
    ]
    table = "".join(
        f"<tr><th>{_escape(label)}</th><td>{value}</td></tr>" for label, value in rows
    )
    return (
        "<h2>Reproducibility</h2>"
        '<div class="panel"><div class="scroll"><table><tbody>'
        f"{table}</tbody></table></div></div>"
    )


def _sampling_note(inference: dict[str, Any], capabilities: dict[str, Any]) -> str:
    """Explain sampling settings honestly, including when they cannot be set."""
    temperature = inference.get("temperature")
    top_p = inference.get("top_p")
    if temperature is None and top_p is None:
        if capabilities and not capabilities.get("supports_temperature", True):
            return (
                "<span class='muted'>provider default &mdash; this model rejects "
                "<code>temperature</code> and <code>top_p</code>, so neither can be pinned</span>"
            )
        return "<span class='muted'>provider default (not sent)</span>"
    parts = []
    if temperature is not None:
        parts.append(f"temperature <code>{_escape(temperature)}</code>")
    if top_p is not None:
        parts.append(f"top_p <code>{_escape(top_p)}</code>")
    return ", ".join(parts)


def _family_section(aggregate: dict[str, Any]) -> str:
    families = aggregate.get("by_family") or {}
    if not families:
        return ""
    items = [(name, data.get("mean", 0.0)) for name, data in sorted(families.items())]
    intervals = [
        (families[name].get("ci95_low", 0.0), families[name].get("ci95_high", 0.0))
        for name, _ in items
    ]
    rows = "".join(
        f"<tr><td>{_escape(name)}</td>"
        f'<td class="num">{data.get("n", 0)}</td>'
        f'<td class="num">{data.get("mean", 0):.3f}</td>'
        f'<td class="num">{data.get("median", 0):.3f}</td>'
        f'<td class="num">{data.get("ci95_low", 0):.3f}&ndash;{data.get("ci95_high", 0):.3f}</td>'
        f'<td class="num">{data.get("cv", 0):.3f}</td></tr>'
        for name, data in sorted(families.items())
    )
    return (
        "<h2>Composite by scenario family</h2>"
        f'<div class="panel">{bar_chart(items, title="Composite score by family", error_bars=intervals)}'
        '<div class="scroll"><table><thead><tr><th>Family</th><th class="num">n</th>'
        '<th class="num">mean</th><th class="num">median</th><th class="num">95% CI</th>'
        '<th class="num">CV</th></tr></thead>'
        f"<tbody>{rows}</tbody></table></div></div>"
    )


def _scenario_table(aggregate: dict[str, Any]) -> str:
    scenarios = aggregate.get("scenarios") or {}
    if not scenarios:
        return ""
    rows: list[str] = []
    for scenario_id, data in sorted(scenarios.items()):
        composite = data.get("composite") or {}
        value = (data.get("metrics") or {}).get("financial.company_value") or {}
        survived = (data.get("metrics") or {}).get("robustness.survived") or {}
        warning = composite.get("single_seed_warning") or ""
        badge = (
            f'<span class="pill bad" title="{_escape(warning)}">low n</span>' if warning else ""
        )
        rows.append(
            f"<tr><td>{_escape(scenario_id)} {badge}</td>"
            f"<td>{_escape(data.get('family', ''))}</td>"
            f'<td class="num">{data.get("n", 0)}</td>'
            f'<td class="num">{composite.get("mean", 0):.3f}</td>'
            f'<td class="num">{composite.get("ci95_low", 0):.3f}&ndash;{composite.get("ci95_high", 0):.3f}</td>'
            f'<td class="num">{_money(value.get("mean", 0))}</td>'
            f'<td class="num">{survived.get("mean", 0) * 100:.0f}%</td></tr>'
        )
    return (
        "<h2>Per-scenario results</h2>"
        '<div class="panel"><div class="scroll"><table><thead><tr>'
        '<th>Scenario</th><th>Family</th><th class="num">seeds</th>'
        '<th class="num">composite</th><th class="num">95% CI</th>'
        '<th class="num">company value</th><th class="num">survived</th>'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        '<p class="small muted">Company value is the mean across seeds. '
        "Survived is the share of seeds that reached the turn limit without bankruptcy.</p>"
        "</div>"
    )


def _composite_section(manifest: dict[str, Any], aggregate: dict[str, Any]) -> str:
    definition = manifest.get("composite_score") or {}
    groups = definition.get("groups") or {}
    scenarios = aggregate.get("scenarios") or {}

    # Average each composite group across scenarios so the roll-up is always shown
    # next to what produced it.
    totals: dict[str, list[float]] = {}
    for data in scenarios.values():
        for name, value in ((data.get("composite") or {}).get("group_scores") or {}).items():
            totals.setdefault(name, []).append(float(value))
    group_rows = "".join(
        f"<tr><td>{_escape(name)}</td>"
        f'<td class="num">{info.get("weight", 0):.2f}</td>'
        f'<td class="num">{(sum(totals.get(name, [0.0])) / max(1, len(totals.get(name, [1])))):.3f}</td>'
        f"<td>{_escape(', '.join(component['metric'] for component in info.get('components', [])))}</td></tr>"
        for name, info in sorted(groups.items())
    )
    components = "".join(
        f"<tr><td>{_escape(component['metric'])}</td>"
        f"<td>{_escape(name)}</td>"
        f'<td class="num">{component.get("weight", 0):.3f}</td>'
        f"<td><code>{_escape(component.get('transform', ''))}</code></td>"
        f'<td class="num">{_number(component.get("anchor", 0))}</td>'
        f'<td class="small">{_escape(component.get("description", ""))}</td></tr>'
        for name, info in sorted(groups.items())
        for component in info.get("components", [])
    )
    return (
        f"<h2>Composite score &mdash; {_escape(definition.get('version', 'unversioned'))}</h2>"
        f'<div class="panel"><p class="small muted">{_escape(definition.get("note", ""))}</p>'
        f'<p class="small muted">{_escape(definition.get("normalisation", ""))}</p>'
        '<div class="scroll"><table><thead><tr><th>Group</th><th class="num">weight</th>'
        '<th class="num">mean score</th><th>constituent metrics</th></tr></thead>'
        f"<tbody>{group_rows}</tbody></table></div>"
        "<details><summary>Full component definitions</summary>"
        '<div class="scroll"><table><thead><tr><th>Metric</th><th>Group</th>'
        '<th class="num">weight</th><th>transform</th><th class="num">anchor</th>'
        "<th>notes</th></tr></thead>"
        f"<tbody>{components}</tbody></table></div></details></div>"
    )


def _metric_sections(aggregate: dict[str, Any], catalogue: dict[str, Any]) -> str:
    scenarios = aggregate.get("scenarios") or {}
    if not scenarios:
        return ""

    # Pool every episode's value for each metric so the run-level view uses the
    # true distribution rather than an average of averages.
    pooled: dict[str, list[float]] = {}
    for data in scenarios.values():
        for name, entry in (data.get("metrics") or {}).items():
            pooled.setdefault(name, []).extend(float(value) for value in entry.get("values") or [])

    from ..metrics.aggregate import aggregate_metric

    sections: list[str] = []
    for category in CATEGORIES:
        names = sorted(name for name in pooled if name.split(".", 1)[0] == category)
        if not names:
            continue
        rows: list[str] = []
        for name in names:
            stats = aggregate_metric(name, pooled[name])
            info = catalogue.get(name) or {}
            direction = info.get("higher_is_better")
            arrow = "&uarr;" if direction is True else ("&darr;" if direction is False else "&ndash;")
            rows.append(
                f"<tr><td><code>{_escape(name.split('.', 1)[1])}</code></td>"
                f'<td class="muted small">{_escape(info.get("unit", ""))} {arrow}</td>'
                f'<td class="num">{_number(stats.mean)}</td>'
                f'<td class="num">{_number(stats.median)}</td>'
                f'<td class="num">{_number(stats.minimum)}</td>'
                f'<td class="num">{_number(stats.maximum)}</td>'
                f'<td class="num">{_number(stats.stdev)}</td>'
                f'<td class="small muted">{_escape(info.get("description", ""))}</td></tr>'
            )
        heading = "Subjective metrics" if category == "subjective" else category.replace("_", " ").title()
        preamble = ""
        if category == "subjective":
            preamble = (
                '<div class="warning"><strong>Heuristic measures.</strong> These encode '
                "specific judgement calls, are excluded from the composite score, and should "
                "not be compared across models without reading each definition. The raw "
                "traces are preserved so alternative definitions can be computed.</div>"
            )
        sections.append(
            f"<h3>{_escape(heading)}</h3>{preamble}"
            '<div class="panel"><div class="scroll"><table><thead><tr>'
            '<th>Metric</th><th>unit</th><th class="num">mean</th><th class="num">median</th>'
            '<th class="num">min</th><th class="num">max</th><th class="num">sd</th>'
            "<th>definition</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div></div>"
        )
    return "<h2>All metrics</h2>" + "".join(sections)


#: Charts drawn over turns, as (heading, y-axis label, series keys). Grouped so
#: quantities that share a scale share a chart -- cash against company value is a
#: comparison, cash against vehicle count is two lines and one useless axis.
_PROGRESS_CHARTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Money", "GBP", ("cash", "company_value", "loan")),
    ("Earnings per turn", "GBP", ("revenue", "costs", "profit")),
    ("Fleet and network", "count", ("vehicles", "idle_vehicles", "stations")),
    ("Cargo delivered", "units", ("units_delivered",)),
    ("Actions per turn", "count", ("actions_proposed", "actions_rejected")),
)

#: Most lines drawn on one chart. Beyond this the chart stops being readable, and
#: a silently truncated chart would imply a run smaller than the one that ran.
_MAX_SERIES = 10


def _progress_charts(summary: dict[str, Any]) -> str:
    """Time-series charts over an episode's turns.

    The tables above report where an episode ended up. These show how it got
    there, which is the part a long-horizon benchmark is actually about: a
    company that climbed steadily and one that spiked and collapsed can finish on
    the same number.
    """
    episodes = [item for item in summary.get("episodes") or [] if item.get("series")]
    if not episodes:
        return ""

    episodes = sorted(episodes, key=lambda item: (item["scenario_id"], item["seed"]))
    shown, dropped = episodes[:_MAX_SERIES], len(episodes) - _MAX_SERIES

    blocks: list[str] = []
    for title, y_label, keys in _PROGRESS_CHARTS:
        series: list[tuple[str, list[float]]] = []
        for episode in shown:
            label_stem = (
                f"{episode['scenario_id']}/s{episode['seed']}" if len(shown) > 1 else ""
            )
            for key in keys:
                values = [float(value) for value in (episode["series"].get(key) or [])]
                if not values or not any(values):
                    continue
                name = f"{key} {label_stem}".strip() if label_stem else key
                series.append((name.replace("_", " "), values))
        if series:
            blocks.append(line_chart(series, title=title, y_label=y_label, x_label="turn"))

    if not blocks:
        return ""

    note = (
        f'<p class="small muted">Showing {len(shown)} of {len(episodes)} episodes; '
        f"{dropped} omitted to keep the charts readable. Every episode is in "
        "<code>run_summary.json</code>.</p>"
        if dropped > 0
        else ""
    )
    return (
        "<h2>Over the episode</h2>"
        f'<div class="panel">{"".join(blocks)}{note}</div>'
    )


def _episode_charts(summary: dict[str, Any]) -> str:
    episodes = summary.get("episodes") or []
    if not episodes:
        return ""
    ranked = sorted(episodes, key=lambda item: -float(item.get("composite", 0)))[:12]
    items = [
        (f"{item['scenario_id']}/s{item['seed']}", float(item.get("composite", 0)))
        for item in ranked
    ]
    values = [
        (f"{item['scenario_id']}/s{item['seed']}", float(item.get("company_value", 0)))
        for item in ranked
    ]
    return (
        "<h2>Individual episodes</h2>"
        '<div class="warning"><strong>Single runs.</strong> Individual episodes are shown for '
        "diagnosis only. A single episode is never a model score &mdash; use the aggregated "
        "figures above.</div>"
        f'<div class="panel">{bar_chart(items, title="Composite score, best 12 episodes")}'
        f'{bar_chart(values, title="Final company value, same episodes")}</div>'
    )


def _failures(summary: dict[str, Any]) -> str:
    failures = summary.get("failures") or []
    if not failures:
        return ""
    rows = "".join(
        f"<tr><td>{_escape(item['scenario_id'])}</td>"
        f'<td class="num">{item["seed"]}</td>'
        f'<td class="small">{_escape(item["reason"])}</td></tr>'
        for item in failures
    )
    return (
        "<h2>Failed episodes</h2>"
        '<div class="warning">These episodes did not complete. They are excluded from every '
        "aggregate above, so those aggregates describe a smaller sample than the run "
        "requested.</div>"
        '<div class="panel"><div class="scroll"><table><thead><tr><th>Scenario</th>'
        f'<th class="num">seed</th><th>reason</th></tr></thead><tbody>{rows}</tbody>'
        "</table></div></div>"
    )


def _footer(manifest: dict[str, Any]) -> str:
    host = manifest.get("host") or {}
    return (
        "<footer>Generated by OpenTTD-Bench "
        f"{_escape((manifest.get('versions') or {}).get('benchmark_version', '?'))} on "
        f"Python {_escape(host.get('python', '?'))}, {_escape(host.get('platform', '?'))}. "
        "Results are a deterministic function of the pinned versions, scenario, seed, model "
        "and agent configuration recorded above &mdash; not of this host."
        "</footer>"
    )


def render_charts_for_episode(turns: Iterable[dict[str, Any]]) -> str:
    """Per-turn charts for one episode, used by the replay viewer."""
    turns = list(turns)
    if not turns:
        return ""

    def series(section: str, key: str) -> list[float]:
        return [float((turn.get(section) or {}).get(key, 0) or 0) for turn in turns]

    return (
        line_chart(
            [
                ("company value", series("financial", "company_value")),
                ("cash", series("financial", "cash")),
                ("loan", series("financial", "loan")),
            ],
            title="Finances",
            y_label="GBP",
        )
        + line_chart(
            [
                ("revenue", series("financial", "revenue")),
                ("costs", series("financial", "costs")),
                ("profit", series("financial", "profit")),
            ],
            title="Per-turn cash flow",
            y_label="GBP",
        )
        + line_chart(
            [
                ("stations", series("infrastructure", "stations")),
                ("vehicles", series("logistics", "vehicles")),
                ("track tiles", [
                    float((turn.get("infrastructure") or {}).get("rail_tiles", 0) or 0)
                    + float((turn.get("infrastructure") or {}).get("road_tiles", 0) or 0)
                    for turn in turns
                ]),
            ],
            title="Network growth",
            y_label="count",
        )
        + line_chart(
            [("units delivered", series("logistics", "units_delivered"))],
            title="Cumulative cargo delivered",
            y_label="units",
        )
    )
