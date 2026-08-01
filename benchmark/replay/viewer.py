"""The static replay viewer.

One self-contained HTML file per episode: a turn timeline, the action diff for each
turn, metric graphs, and the full decision history including the raw prompt and
response. It is generated from the recorded artefacts and contains no live data, so
it can be attached to a bug report or archived alongside a paper.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from ..core.jsonio import dumps
from ..dashboard.assets import style_tag
from ..dashboard.report import render_charts_for_episode
from .reader import EpisodeReplay, load_replay


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def render_replay_viewer(replay: EpisodeReplay) -> str:
    """Render the replay viewer for one episode."""
    metrics = replay.episode.get("metrics") or {}
    value = ((replay.episode.get("episode") or {}).get("final") or {}).get("company_value")
    provider = (replay.manifest.get("provider") or {})

    body = [
        "<header>"
        f"<h1>Replay &mdash; {_escape(replay.scenario_id)} / seed {replay.seed}</h1>"
        f'<p class="subtitle">{_escape(provider.get("model", "unknown model"))} '
        f"({_escape(provider.get('provider', '?'))}) &middot; "
        f"{len(replay.turns)} turns &middot; {replay.action_count} accepted actions"
        + (f" &middot; company value £{int(value):,}" if isinstance(value, (int, float)) else "")
        + "</p></header>"
    ]
    body.append(_verification_panel(replay))
    body.append(_summary_tiles(replay, metrics))
    body.append("<h2>Metric graphs</h2>")
    body.append(
        f'<div class="panel">{render_charts_for_episode(turn.record for turn in replay.turns)}</div>'
    )
    body.append(_timeline(replay))
    body.append(_decision_history(replay))
    body.append(
        "<footer>Generated from the recorded per-turn artefacts. This file is read-only: "
        "the benchmark never edits a replay, and every figure here is derived from "
        "<code>turns/*/</code>.</footer>"
    )

    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Replay {_escape(replay.scenario_id)} seed {replay.seed}</title>"
        f"{style_tag()}</head>"
        f'<body><div class="wrap">{"".join(body)}</div></body></html>\n'
    )


def _verification_panel(replay: EpisodeReplay) -> str:
    digests = [digest for digest in replay.recorded_digests if digest]
    if not digests:
        return (
            '<div class="warning">This recording contains no per-turn state digests, so it '
            "cannot be verified by replay. Re-run with a current benchmark version to get a "
            "verifiable trace.</div>"
        )
    return (
        f'<div class="panel small muted">This episode recorded {len(digests)} per-turn state '
        "digests. Run <code>python -m benchmark verify</code> against this episode to "
        "re-execute the recorded actions and confirm every digest reproduces.</div>"
    )


def _summary_tiles(replay: EpisodeReplay, metrics: dict[str, Any]) -> str:
    final = replay.turns[-1].record if replay.turns else {}
    financial = final.get("financial") or {}
    tiles = [
        ("Company value", f"£{int(financial.get('company_value', 0)):,}"),
        ("Cash", f"£{int(financial.get('cash', 0)):,}"),
        ("Loan", f"£{int(financial.get('loan', 0)):,}"),
        ("Delivered", f"{int((final.get('logistics') or {}).get('units_delivered', 0)):,}"),
        ("Termination", _escape(replay.episode.get("episode", {}).get("termination_reason", "?"))
         if isinstance(replay.episode.get("episode"), dict)
         else _escape(replay.episode.get("termination_reason", "?"))),
    ]
    cells = "".join(
        f'<div class="tile"><div class="label">{_escape(label)}</div>'
        f'<div class="value">{value}</div></div>'
        for label, value in tiles
    )
    return f'<div class="tiles">{cells}</div>'


def _timeline(replay: EpisodeReplay) -> str:
    rows: list[str] = []
    previous_goals: list[str] = []
    for turn in replay.turns:
        record = turn.record
        financial = record.get("financial") or {}
        goals = turn.plan_goals
        # The action diff: what changed relative to the previous turn's plan.
        added = [goal for goal in goals if goal not in previous_goals]
        dropped = [goal for goal in previous_goals if goal not in goals]
        diff_parts = []
        if added:
            diff_parts.append(f"<span class='pill good'>+{_escape(', '.join(added))}</span>")
        if dropped:
            diff_parts.append(f"<span class='pill bad'>-{_escape(', '.join(dropped))}</span>")
        previous_goals = goals

        accepted_names = [str(action.get("action")) for action in turn.accepted]
        rows.append(
            f"<tr><td class='num'>{turn.turn}</td><td>{_escape(turn.date)}</td>"
            f"<td class='num'>£{int(financial.get('company_value', 0)):,}</td>"
            f"<td class='num'>£{int(financial.get('profit', 0)):,}</td>"
            f"<td class='num'>{len(turn.accepted)}/{len(turn.accepted) + len(turn.rejected)}</td>"
            f"<td class='small'>{_escape(', '.join(accepted_names) or 'none')}</td>"
            f"<td class='small'>{''.join(diff_parts)}</td></tr>"
        )
    return (
        "<h2>Timeline</h2>"
        '<div class="panel"><div class="scroll"><table><thead><tr>'
        '<th class="num">turn</th><th>date</th><th class="num">value</th>'
        '<th class="num">profit</th><th class="num">accepted</th><th>actions</th>'
        "<th>plan diff</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div></div>"
    )


def _decision_history(replay: EpisodeReplay) -> str:
    blocks: list[str] = []
    for turn in replay.turns:
        rejected = "".join(
            f"<li><code>{_escape(entry['action'].get('action'))}</code> "
            f"&mdash; rejected at <em>{_escape(entry.get('stage'))}</em>: "
            f"{_escape('; '.join(entry.get('errors') or []))}</li>"
            for entry in turn.rejected
        )
        accepted = "".join(
            f"<li><code>{_escape(dumps(action))}</code></li>" for action in turn.accepted
        )
        blocks.append(
            f"<details><summary>Turn {turn.turn} &mdash; {_escape(turn.date)}</summary>"
            f'<div class="panel">'
            + (
                f"<h3>Plan</h3><p>{_escape(', '.join(turn.plan_goals)) or '<em>none stated</em>'}</p>"
                if turn.plan_goals
                else ""
            )
            + (f"<h3>Thoughts</h3><p class='small'>{_escape(turn.thoughts)}</p>" if turn.thoughts else "")
            + (
                f"<h3>Reasoning summary</h3><p class='small muted'>{_escape(turn.reasoning)}</p>"
                if turn.reasoning
                else ""
            )
            + (f"<h3>Accepted actions</h3><ul class='small'>{accepted}</ul>" if accepted else "")
            + (f"<h3>Rejected actions</h3><ul class='small'>{rejected}</ul>" if rejected else "")
            + (f"<h3>Notes carried forward</h3><p class='small'>{_escape(turn.notes)}</p>" if turn.notes else "")
            + "<details><summary>Raw prompt</summary>"
            f"<pre class='small scroll'>{_escape(turn.prompt)}</pre></details>"
            "<details><summary>Raw response</summary>"
            f"<pre class='small scroll'>{_escape(turn.response)}</pre></details>"
            "</div></details>"
        )
    return "<h2>Decision history</h2>" + "".join(blocks)


def write_viewer(episode_dir: str | Path, *, output: str | Path | None = None) -> Path:
    """Render and write ``replay.html`` for one episode."""
    replay = load_replay(episode_dir)
    destination = Path(output) if output else Path(episode_dir) / "replay.html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_replay_viewer(replay), encoding="utf-8")
    return destination
