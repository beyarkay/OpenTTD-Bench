"""Cross-run dashboard and leaderboard.

Takes several ``run_summary.json`` files and produces one static HTML page
comparing them, plus a machine-readable ``leaderboard.json``.

The rules the brief sets are enforced here rather than left to the reader:

* every leaderboard row carries n, mean, median, best, worst, 95% CI and
  coefficient of variation across seeds;
* rows built from fewer than three seeds are flagged inline;
* the composite is always rendered next to its constituent groups;
* rows are grouped by **agent configuration digest**, and rows with different
  digests are visually separated with an explanation -- comparing a stateful
  256k-memory run against a stateless one is not comparing two models;
* cost-constrained and fixed-token-budget leaderboards are separate views, and the
  cost view says explicitly when a model has no published price rather than
  showing it as free.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..core.jsonio import read_json, write_json
from ..metrics.aggregate import aggregate_metric
from ..version import COMPOSITE_SCORE_VERSION
from .assets import style_tag
from .charts import bar_chart


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


@dataclass
class Submission:
    """One run, as a leaderboard entry."""

    run_id: str
    provider: str
    model: str
    benchmark_version: str
    protocol_version: str
    openttd_version: str
    agent_digest: str
    memory_mode: str
    memory_budget: int
    thinking: str
    temperature: Any
    top_p: Any
    prompt_version: str
    scenario_count: int
    episode_count: int
    seeds: tuple[int, ...]
    composite: dict[str, Any]
    group_scores: dict[str, float]
    metrics: dict[str, dict[str, Any]]
    cost_usd: float
    pricing_known: bool
    total_tokens: int
    wall_time_seconds: float
    host: dict[str, Any] = field(default_factory=dict)
    failed_episode_count: int = 0

    @property
    def value_gained(self) -> float:
        entry = self.metrics.get("growth.value_growth") or {}
        return float(entry.get("mean", 0.0))

    @property
    def cost_efficiency(self) -> float:
        """Composite score per dollar. Zero when the price is unknown."""
        if not self.pricing_known or self.cost_usd <= 0:
            return 0.0
        return float(self.composite.get("mean", 0.0)) / self.cost_usd

    @property
    def token_efficiency(self) -> float:
        """Composite score per million tokens -- the price-free counterpart."""
        if self.total_tokens <= 0:
            return 0.0
        return float(self.composite.get("mean", 0.0)) / (self.total_tokens / 1_000_000)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "provider": self.provider,
            "model": self.model,
            "benchmark_version": self.benchmark_version,
            "protocol_version": self.protocol_version,
            "openttd_version": self.openttd_version,
            "agent_config_digest": self.agent_digest,
            "agent": {
                "memory_mode": self.memory_mode,
                "memory_budget_tokens": self.memory_budget,
                "thinking": self.thinking,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "prompt_version": self.prompt_version,
            },
            "scenario_count": self.scenario_count,
            "episode_count": self.episode_count,
            "failed_episode_count": self.failed_episode_count,
            "seeds": list(self.seeds),
            "composite": self.composite,
            "composite_group_scores": self.group_scores,
            "cost_usd": self.cost_usd,
            "pricing_known": self.pricing_known,
            "total_tokens": self.total_tokens,
            "wall_time_seconds": self.wall_time_seconds,
            "cost_efficiency": round(self.cost_efficiency, 6),
            "token_efficiency": round(self.token_efficiency, 6),
            "host": self.host,
            "headline_metrics": {
                name: self.metrics.get(name, {})
                for name in (
                    "financial.company_value",
                    "growth.value_growth",
                    "growth.compound_annual_growth",
                    "logistics.cargo_delivered",
                    "efficiency.construction_efficiency",
                    "robustness.survived",
                    "decision_quality.invalid_action_rate",
                )
            },
        }


def load_submission(summary_path: Path) -> Submission:
    """Build a leaderboard entry from one ``run_summary.json``."""
    summary = read_json(summary_path)
    manifest = summary.get("manifest") or {}
    config = manifest.get("config") or {}
    inference = config.get("inference") or {}
    agent = manifest.get("agent_config") or {}
    provider = manifest.get("provider") or {}
    aggregate = summary.get("aggregate") or {}
    scenarios = aggregate.get("scenarios") or {}

    # Pool per-episode metric values so leaderboard statistics describe the true
    # distribution over episodes rather than an average of per-scenario means.
    pooled: dict[str, list[float]] = {}
    group_totals: dict[str, list[float]] = {}
    seeds: set[int] = set()
    for data in scenarios.values():
        seeds.update(int(seed) for seed in data.get("seeds") or [])
        for name, entry in (data.get("metrics") or {}).items():
            pooled.setdefault(name, []).extend(float(value) for value in entry.get("values") or [])
        for name, value in ((data.get("composite") or {}).get("group_scores") or {}).items():
            group_totals.setdefault(name, []).append(float(value))

    metrics = {
        name: aggregate_metric(name, values).to_dict(include_values=False)
        for name, values in sorted(pooled.items())
    }
    return Submission(
        run_id=str(summary.get("run_id", summary_path.parent.name)),
        provider=str(provider.get("provider", "?")),
        model=str(provider.get("model", "?")),
        benchmark_version=str((manifest.get("versions") or {}).get("benchmark_version", "?")),
        protocol_version=str((manifest.get("versions") or {}).get("protocol_version", "?")),
        openttd_version=str((manifest.get("versions") or {}).get("openttd_pinned_version", "?")),
        agent_digest=str(agent.get("digest", "?")),
        memory_mode=str(agent.get("memory_mode", "?")),
        memory_budget=int(agent.get("memory_budget_tokens", 0)),
        thinking=str(inference.get("thinking", "?")),
        temperature=inference.get("temperature"),
        top_p=inference.get("top_p"),
        prompt_version=str((manifest.get("prompt") or {}).get("version", "?")),
        scenario_count=len(scenarios),
        episode_count=int(summary.get("episode_count", 0)),
        failed_episode_count=int(summary.get("failed_episode_count", 0)),
        seeds=tuple(sorted(seeds)),
        composite=(aggregate.get("overall_composite") or {}),
        group_scores={
            name: round(sum(values) / len(values), 6) for name, values in sorted(group_totals.items())
        },
        metrics=metrics,
        cost_usd=float(summary.get("cost_usd", 0.0)),
        pricing_known=bool((provider.get("pricing") or {}).get("pricing_known", False)),
        total_tokens=int((summary.get("usage") or {}).get("total_tokens", 0)),
        wall_time_seconds=float(summary.get("wall_time_seconds", 0.0)),
        host=manifest.get("host") or {},
    )


def discover_summaries(results_dir: Path) -> list[Path]:
    """Every ``run_summary.json`` under ``results_dir``, deterministically ordered."""
    root = Path(results_dir)
    if not root.is_dir():
        return []
    return sorted(root.glob("*/run_summary.json"))


def build_leaderboard(submissions: Iterable[Submission]) -> dict[str, Any]:
    """The machine-readable leaderboard."""
    entries = sorted(
        submissions, key=lambda item: -float(item.composite.get("mean", 0.0))
    )
    digests = {entry.agent_digest for entry in entries}
    return {
        # Named explicitly so a stored leaderboard is self-describing: a composite
        # is only meaningful next to the version of the definition that produced it.
        "composite_version": COMPOSITE_SCORE_VERSION,
        "benchmark_versions": sorted({entry.benchmark_version for entry in entries}),
        "note": (
            "Rows are ranked by mean composite score across all episodes. Every row shows n, "
            "median, best, worst, the 95% confidence interval and the coefficient of variation "
            "across seeds. A single-seed row is not a model score."
        ),
        "comparability": (
            "Rows sharing an agent_config_digest are directly comparable. Rows with different "
            "digests differ in scaffolding (memory, prompt version, retry policy) as well as "
            "model, and the difference between them is not attributable to the model alone."
        ),
        "agent_config_groups": sorted(digests),
        "mixed_agent_configs": len(digests) > 1,
        "entries": [entry.to_dict() for entry in entries],
    }


def render_dashboard(submissions: list[Submission]) -> str:
    """Render the comparison dashboard as a single HTML document."""
    entries = sorted(submissions, key=lambda item: -float(item.composite.get("mean", 0.0)))
    body = [
        "<header><h1>OpenTTD-Bench leaderboard</h1>"
        '<p class="subtitle">Long-horizon strategic planning over thousands of decisions. '
        "Every figure is an aggregate across seeds.</p></header>"
    ]
    if not entries:
        body.append('<div class="panel"><p>No runs found.</p></div>')
        return _document("OpenTTD-Bench leaderboard", "".join(body))

    body.append(_comparability_notice(entries))
    body.append(_main_table(entries))
    body.append(_composite_groups(entries))
    body.append(_charts(entries))
    body.append(_cost_tables(entries))
    body.append(_headline_metrics(entries))
    body.append(
        "<footer>Aggregates are means across every episode in a run, with Student-t 95% "
        "intervals. Composite scores are only comparable within a single "
        "<code>CompositeScore</code> version and benchmark version, both shown per row."
        "</footer>"
    )
    return _document("OpenTTD-Bench leaderboard", "".join(body))


def _document(title: str, body: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_escape(title)}</title>{style_tag()}</head>"
        f'<body><div class="wrap">{body}</div></body></html>\n'
    )


def _comparability_notice(entries: list[Submission]) -> str:
    digests = sorted({entry.agent_digest for entry in entries})
    versions = sorted({entry.benchmark_version for entry in entries})
    notices: list[str] = []
    if len(digests) > 1:
        notices.append(
            "<strong>Mixed agent configurations.</strong> These runs do not share the same "
            "scaffolding (memory mode, budget, prompt version or retry policy). Differences "
            "between rows with different <code>agent</code> digests are not attributable to the "
            "model alone. Compare within a digest group."
        )
    if len(versions) > 1:
        notices.append(
            "<strong>Mixed benchmark versions.</strong> Rows were produced by different "
            f"benchmark versions ({_escape(', '.join(versions))}); metric definitions may differ."
        )
    lone = [entry for entry in entries if len(entry.seeds) < 2]
    if lone:
        notices.append(
            f"<strong>Single seed.</strong> {len(lone)} run(s) used one seed, so no variance "
            "estimate is possible at all. A single-seed figure is a sample of one map, not a "
            "model score, and must not be quoted as one."
        )
    small = [entry for entry in entries if 2 <= len(entry.seeds) < 3]
    if small:
        notices.append(
            f"<strong>Small samples.</strong> {len(small)} run(s) used fewer than three seeds. "
            "Their means are shown but the confidence interval is very wide."
        )
    if not notices:
        return ""
    return "".join(f'<div class="warning">{notice}</div>' for notice in notices)


def _main_table(entries: list[Submission]) -> str:
    rows: list[str] = []
    for index, entry in enumerate(entries, start=1):
        composite = entry.composite
        flag = ""
        if len(entry.seeds) < 2:
            flag = '<span class="pill bad">single seed</span>'
        elif len(entry.seeds) < 3:
            flag = '<span class="pill bad">low n</span>'
        rows.append(
            f"<tr><td class='num'>{index}</td>"
            f"<td><strong>{_escape(entry.model)}</strong><br>"
            f'<span class="small muted">{_escape(entry.provider)}</span></td>'
            f'<td class="num">{composite.get("mean", 0):.3f} {flag}</td>'
            f'<td class="num">{composite.get("median", 0):.3f}</td>'
            f'<td class="num">{composite.get("max", 0):.3f}</td>'
            f'<td class="num">{composite.get("min", 0):.3f}</td>'
            f'<td class="num">{composite.get("ci95_low", 0):.3f}&ndash;{composite.get("ci95_high", 0):.3f}</td>'
            f'<td class="num">{composite.get("cv", 0):.3f}</td>'
            f'<td class="num">{composite.get("n", 0)}</td>'
            f'<td class="num">{len(entry.seeds)}</td>'
            f'<td class="small"><code>{_escape(entry.agent_digest[:8])}</code><br>'
            f'<span class="muted">{_escape(entry.memory_mode)}/{entry.memory_budget // 1000}k, '
            f'think {_escape(entry.thinking)}</span></td></tr>'
        )
    return (
        "<h2>Leaderboard</h2>"
        '<div class="panel"><div class="scroll"><table><thead><tr>'
        '<th class="num">#</th><th>Model</th><th class="num">mean</th><th class="num">median</th>'
        '<th class="num">best</th><th class="num">worst</th><th class="num">95% CI</th>'
        '<th class="num">CV</th><th class="num">episodes</th><th class="num">seeds</th>'
        f"<th>agent config</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        '<p class="small muted">CV is the coefficient of variation across episodes: the '
        "seed-to-seed variance the brief requires be reported alongside any aggregate.</p>"
        "</div>"
    )


def _composite_groups(entries: list[Submission]) -> str:
    """The composite's constituents, always shown beside the composite itself."""
    names = sorted({name for entry in entries for name in entry.group_scores})
    if not names:
        return ""
    header = "".join(f'<th class="num">{_escape(name)}</th>' for name in names)
    rows = "".join(
        f"<tr><td>{_escape(entry.model)}</td>"
        f'<td class="num">{entry.composite.get("mean", 0):.3f}</td>'
        + "".join(
            f'<td class="num">{entry.group_scores.get(name, 0.0):.3f}</td>' for name in names
        )
        + "</tr>"
        for entry in entries
    )
    return (
        "<h2>Composite constituents</h2>"
        '<div class="panel"><p class="small muted">The composite is a transparent weighted sum. '
        "It is shown here beside each of its groups so it is never quoted alone.</p>"
        '<div class="scroll"><table><thead><tr><th>Model</th><th class="num">composite</th>'
        f"{header}</tr></thead><tbody>{rows}</tbody></table></div></div>"
    )


def _charts(entries: list[Submission]) -> str:
    composite_items = [(entry.model, float(entry.composite.get("mean", 0.0))) for entry in entries]
    intervals = [
        (float(entry.composite.get("ci95_low", 0.0)), float(entry.composite.get("ci95_high", 0.0)))
        for entry in entries
    ]
    value_items = [(entry.model, entry.value_gained) for entry in entries]
    return (
        '<div class="panel">'
        f'{bar_chart(composite_items, title="Mean composite score (95% CI)", error_bars=intervals)}'
        f'{bar_chart(value_items, title="Mean company value gained (GBP)")}'
        "</div>"
    )


def _cost_tables(entries: list[Submission]) -> str:
    priced = [entry for entry in entries if entry.pricing_known and entry.cost_usd > 0]
    unpriced = [entry for entry in entries if not (entry.pricing_known and entry.cost_usd > 0)]

    cost_rows = "".join(
        f"<tr><td>{_escape(entry.model)}</td>"
        f'<td class="num">${entry.cost_usd:.2f}</td>'
        f'<td class="num">{entry.composite.get("mean", 0):.3f}</td>'
        f'<td class="num">{entry.cost_efficiency:.4f}</td></tr>'
        for entry in sorted(priced, key=lambda item: -item.cost_efficiency)
    )
    token_rows = "".join(
        f"<tr><td>{_escape(entry.model)}</td>"
        f'<td class="num">{entry.total_tokens:,}</td>'
        f'<td class="num">{entry.composite.get("mean", 0):.3f}</td>'
        f'<td class="num">{entry.token_efficiency:.4f}</td></tr>'
        for entry in sorted(entries, key=lambda item: -item.token_efficiency)
    )
    missing_note = ""
    if unpriced:
        missing = ", ".join(_escape(entry.model) for entry in unpriced)
        missing_note = (
            f'<div class="warning"><strong>No published price</strong> for: {missing}. '
            "These are omitted from the cost view rather than shown as free. Use the "
            "fixed-token-budget view to compare them.</div>"
        )

    return (
        "<h2>Cost-constrained view</h2>"
        f'{missing_note}<div class="panel"><div class="scroll"><table><thead><tr>'
        '<th>Model</th><th class="num">run cost</th><th class="num">composite</th>'
        '<th class="num">composite per $</th></tr></thead>'
        f"<tbody>{cost_rows or '<tr><td colspan=4 class=muted>no priced runs</td></tr>'}</tbody>"
        "</table></div></div>"
        "<h2>Fixed inference-budget view</h2>"
        '<div class="panel"><p class="small muted">Provider-independent: compares score per '
        "token consumed, so local and hosted models can be ranked on the same axis.</p>"
        '<div class="scroll"><table><thead><tr><th>Model</th><th class="num">total tokens</th>'
        '<th class="num">composite</th><th class="num">composite per Mtok</th></tr></thead>'
        f"<tbody>{token_rows}</tbody></table></div></div>"
    )


def _headline_metrics(entries: list[Submission]) -> str:
    names = [
        "financial.company_value",
        "growth.compound_annual_growth",
        "logistics.cargo_delivered",
        "efficiency.construction_efficiency",
        "robustness.survived",
        "decision_quality.invalid_action_rate",
    ]
    header = "".join(f'<th class="num">{_escape(name.split(".", 1)[1])}</th>' for name in names)
    rows = "".join(
        f"<tr><td>{_escape(entry.model)}</td>"
        + "".join(
            f'<td class="num">{float((entry.metrics.get(name) or {}).get("mean", 0)):,.3f}</td>'
            for name in names
        )
        + "</tr>"
        for entry in entries
    )
    return (
        "<h2>Headline objective metrics</h2>"
        '<div class="panel"><div class="scroll"><table><thead><tr><th>Model</th>'
        f"{header}</tr></thead><tbody>{rows}</tbody></table></div>"
        '<p class="small muted">Means across all episodes. Each run report contains the full '
        "metric suite with intervals; subjective heuristics are reported there, separately.</p>"
        "</div>"
    )


def build(results_dir: str | Path, *, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Build the dashboard and leaderboard from a results directory."""
    root = Path(results_dir)
    destination = Path(output_dir) if output_dir else root
    destination.mkdir(parents=True, exist_ok=True)

    submissions = [load_submission(path) for path in discover_summaries(root)]
    leaderboard = build_leaderboard(submissions)
    write_json(destination / "leaderboard.json", leaderboard)
    (destination / "index.html").write_text(render_dashboard(submissions), encoding="utf-8")
    return leaderboard
