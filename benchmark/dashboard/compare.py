"""One page comparing every run, one line per episode.

The leaderboard in :mod:`benchmark.dashboard.build` answers "which model scored
best", and the per-run report answers "what happened in this run". Neither
answers the question you actually have with several runs in hand: *where do they
diverge, and when*. A model that ends at the same company value having built
twice the network is not the same result, and a table of final figures cannot
show it.

So this is small multiples over the per-turn series every episode already
records: one plot per quantity, one line per episode, and **every episode of the
same model in the same colour**, because the comparison that matters is between
models and the spread within a model is the noise around it.

Two things are deliberately loud rather than buried in a footnote:

* **Runs with different protocol versions are not comparable** and are drawn in a
  separate group with the reason stated. The observation changed shape; an
  episode planned against the old one is a different experiment.
* **Runs with different agent-configuration digests** are flagged the same way,
  on the same argument the leaderboard makes.
"""

from __future__ import annotations

import html
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..core.jsonio import read_json
from .assets import style_tag
from .charts import _plot, chart_library_tag

#: One colour per model, assigned in first-seen order. Distinguishable in both
#: themes and under the common forms of colour-vision deficiency.
MODEL_COLOURS: tuple[str, ...] = (
    "#3d7dd6",  # blue
    "#d97a2b",  # orange
    "#2e8b6f",  # teal
    "#9a5bb5",  # purple
    "#c2483f",  # red
    "#7a7f45",  # olive
    "#3f8fa3",  # cyan
    "#b5566f",  # rose
)


#: What to plot, in the order a reader wants it: the headline first, then what
#: produced it, then what the agent was doing to get there. ``turn`` is the axis.
#:
#: Each carries what the number means and which way is good, because most of
#: these are not self-evident and several are actively misleading without it --
#: more vehicles is not better, and a company value of £1 is a floor rather than
#: a collapse. ``want`` is "up", "down" or "" for a quantity that is neither.
PANELS: tuple[tuple[str, str, bool, str, str], ...] = (
    ("company_value", "Company value", True, "up",
     "What OpenTTD says the company is worth, and the benchmark's headline. It "
     "floors at £1 while debts exceed assets, so an early £1 means 'not yet', "
     "not 'collapsed'."),
    ("net_worth", "Net worth", True, "up",
     "Cash minus loan. Starts negative, because the company opens with a £100k "
     "loan against £100k cash, and is the figure that actually moves early on."),
    ("cash", "Cash", True, "",
     "Money on hand. Neither high nor low is good in itself -- cash doing "
     "nothing earns nothing -- but running out with no assets ends the episode."),
    ("profit", "Profit this turn", True, "up",
     "Revenue minus costs for this turn alone."),
    ("revenue", "Revenue this turn", True, "up",
     "Earned this turn by delivering cargo. Payment rises with distance and "
     "falls the longer cargo spends in transit."),
    ("costs", "Costs this turn", True, "down",
     "Spent this turn on running costs, maintenance, loan interest and "
     "construction. Building shows up here as a spike, which is not a problem."),
    ("loan", "Loan", True, "down",
     "Borrowed money outstanding. Interest accrues every turn, so a loan that "
     "is not buying something which earns more is a straight subtraction."),
    ("units_delivered", "Cargo delivered", False, "up",
     "Units of cargo delivered this turn. The clearest sign the network works "
     "at all: a company with routes but no deliveries has built something "
     "that does not connect."),
    ("cargo_waiting", "Cargo waiting", False, "down",
     "Cargo sitting at stations that nothing has collected. A line that climbs "
     "and never falls means the fleet cannot keep up with what it has already "
     "hooked up -- more vehicles, not more stations."),
    ("vehicles", "Vehicles", False, "",
     "Vehicles owned. Not a score: each one costs money every turn whether or "
     "not it is carrying anything."),
    ("idle_vehicles", "Idle vehicles", False, "down",
     "Vehicles stopped or in a depot. They still cost their running charge, so "
     "these are pure loss."),
    ("stations", "Stations", False, "",
     "Stations built. Not a score either -- an unserved station collects "
     "nothing and is charged maintenance."),
    ("depots", "Depots", False, "",
     "Depots built. A route needs one to buy and service vehicles; beyond that "
     "they are cost."),
    ("road_tiles", "Road tiles", False, "",
     "Road owned, in tiles. Maintenance scales with it, so more is only better "
     "if it is carrying something."),
    ("rail_tiles", "Rail tiles", False, "",
     "Track owned, in tiles. Same trade as road: it is charged for whether or "
     "not a train uses it."),
    ("industries_connected", "Industries connected", False, "up",
     "Industries inside a station's catchment. Each one is a source of cargo "
     "the company can actually reach."),
    ("towns_served", "Towns served", False, "up",
     "Towns inside a station's catchment. Served towns grow, and growth "
     "compounds, so this is the slow-burning one."),
    ("actions_proposed", "Actions proposed", False, "",
     "How many actions the model asked for this turn. Neither good nor bad: "
     "a turn spent thinking is not a wasted one."),
    ("actions_rejected", "Actions rejected", False, "down",
     "Actions OpenTTD refused. Every rejection is explained back to the model, "
     "so proposing the same refused action again is a mistake rather than "
     "exploration."),
)

#: How a direction reads on the page.
WANT_LABELS = {"up": "higher is better", "down": "lower is better", "": "neither is better"}


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _money(value: float) -> str:
    return f"£{int(value):,}"


@dataclass(frozen=True)
class EpisodeLine:
    """One episode, as a line on every plot."""

    model: str
    provider: str
    run_id: str
    scenario_id: str
    seed: int
    turns: int
    company_value: float
    series: dict[str, list[float]]
    protocol_version: str
    agent_digest: str
    #: True when the episode is still being played. Its line stops wherever the
    #: run has got to, which is not the same thing as a company that stopped
    #: growing there, so the page has to say which it is.
    in_flight: bool = False
    #: Where the per-turn map pictures live, when the run kept any.
    turns_dir: Path | None = None

    def frames(self) -> list[Path]:
        """The map picture from each turn, in order."""
        if self.turns_dir is None or not self.turns_dir.is_dir():
            return []
        return sorted(
            path for path in self.turns_dir.glob("turn-*/map.png") if path.stat().st_size
        )

    @property
    def label(self) -> str:
        running = " (running)" if self.in_flight else ""
        return f"{self.model} · {self.scenario_id} · seed {self.seed}{running}"


def load_episodes(summary_path: Path) -> list[EpisodeLine]:
    """Every episode in one ``run_summary.json``, ready to plot."""
    summary = read_json(summary_path)
    manifest = summary.get("manifest") or {}
    provider = manifest.get("provider") or {}
    agent = manifest.get("agent_config") or {}
    # The manifest files a run's versions under `versions`; older summaries carry
    # protocol_version at the top level. Reading only one of the two published
    # every run as protocol "?", which suppressed the very warning this page
    # exists to raise.
    versions = manifest.get("versions") or {}
    lines: list[EpisodeLine] = []
    for episode in summary.get("episodes") or []:
        series = {
            str(name): [float(value) for value in values]
            for name, values in (episode.get("series") or {}).items()
            if isinstance(values, list)
        }
        if not series:
            continue
        lines.append(
            EpisodeLine(
                model=str(provider.get("model") or summary.get("run_id") or "unknown"),
                provider=str(provider.get("name") or "?"),
                run_id=str(summary.get("run_id") or summary_path.parent.name),
                scenario_id=str(episode.get("scenario_id") or "?"),
                seed=int(episode.get("seed") or 0),
                turns=int(episode.get("turns") or 0),
                company_value=float(episode.get("company_value") or 0),
                series=series,
                protocol_version=str(
                    versions.get("protocol_version")
                    or manifest.get("protocol_version")
                    or "?"
                ),
                agent_digest=str(agent.get("digest") or ""),
                # A summary copied out on its own has no turn directories beside
                # it, and then there are simply no frames to show.
                turns_dir=(
                    summary_path.parent
                    / "episodes"
                    / str(episode.get("scenario_id") or "")
                    / f"seed-{int(episode.get('seed') or 0)}"
                    / "turns"
                ),
            )
        )
    return lines


def discover(results_dir: Path) -> list[Path]:
    """Every ``run_summary.json`` under a directory, plus bare ``*.json`` beside it."""
    found = sorted(results_dir.rglob("run_summary.json"))
    if found:
        return found
    # A results directory of copied-out summaries, which is how runs are archived.
    return sorted(
        path for path in results_dir.glob("*.json")
        if isinstance(read_json(path), dict) and "episodes" in read_json(path)
    )


def discover_in_flight(results_dir: Path) -> list[Path]:
    """Run directories that have started but not finished.

    A run writes ``manifest.json`` when it starts and ``run_summary.json`` when it
    finishes, so a directory with the first and not the second is a run in
    progress -- and waiting an hour to see the first turn of it is no way to watch
    an experiment.
    """
    return sorted(
        path.parent
        for path in results_dir.rglob("manifest.json")
        if not (path.parent / "run_summary.json").exists()
    )


def load_in_flight(run_dir: Path) -> list[EpisodeLine]:
    """Episodes of a running run, built from the turn artefacts it has so far.

    The series are produced by :func:`benchmark.metrics.episode.turn_series`, the
    same function the runner uses for a finished run, so a line does not change
    shape when the run completes -- it only gets longer.
    """
    from ..metrics.episode import EpisodeData, TurnData, turn_series

    manifest = read_json(run_dir / "manifest.json")
    provider = manifest.get("provider") or {}
    versions = manifest.get("versions") or {}
    agent = manifest.get("agent_config") or {}

    lines: list[EpisodeLine] = []
    for episode_dir in sorted(run_dir.glob("episodes/*/seed-*")):
        turns: list[TurnData] = []
        for path in sorted((episode_dir / "turns").glob("turn-*/turn.json")):
            try:
                turns.append(TurnData.from_dict(read_json(path)))
            except (KeyError, ValueError, TypeError):
                # A turn caught mid-write. It will be there next time this runs.
                break
        if not turns:
            continue
        episode = EpisodeData(
            scenario_id=episode_dir.parent.name,
            scenario_family="",
            seed=int(episode_dir.name.replace("seed-", "") or 0),
            turns=tuple(turns),
        )
        lines.append(
            EpisodeLine(
                model=str(provider.get("model") or run_dir.name),
                provider=str(provider.get("provider") or provider.get("name") or "?"),
                run_id=str(manifest.get("run_id") or run_dir.name),
                scenario_id=episode.scenario_id,
                seed=episode.seed,
                turns=len(turns),
                company_value=float((turns[-1].financial or {}).get("company_value", 0) or 0),
                series=turn_series(episode),
                protocol_version=str(versions.get("protocol_version") or "?"),
                agent_digest=str(agent.get("digest") or ""),
                in_flight=True,
                turns_dir=episode_dir / "turns",
            )
        )
    return lines


def _colours(episodes: Sequence[EpisodeLine]) -> dict[str, str]:
    models: list[str] = []
    for episode in episodes:
        if episode.model not in models:
            models.append(episode.model)
    return {
        model: MODEL_COLOURS[index % len(MODEL_COLOURS)]
        for index, model in enumerate(models)
    }


def _panel(
    key: str,
    title: str,
    money: bool,
    want: str,
    blurb: str,
    episodes: Sequence[EpisodeLine],
    colours: dict[str, str],
) -> str:
    traces: list[dict[str, Any]] = []
    for episode in episodes:
        values = episode.series.get(key)
        if not values:
            continue
        axis = episode.series.get("turn") or list(range(1, len(values) + 1))
        traces.append({
            "type": "scatter",
            "mode": "lines",
            "name": episode.label,
            "legendgroup": episode.model,
            "x": axis[: len(values)],
            "y": values,
            # Every episode of a model is drawn identically. Seeds were told
            # apart by dash pattern, which made a plot of six lines read as six
            # different things rather than as two models' worth of spread. The
            # hover names the episode, and the legend can hide one.
            "line": {"color": colours[episode.model], "width": 2},
            "hovertemplate": (
                "£%{y:,.0f}<extra>%{fullData.name}</extra>" if money
                else "%{y:,.4~f}<extra>%{fullData.name}</extra>"
            ),
        })
    if not traces:
        return ""

    negative = any(value < 0 for trace in traces for value in trace["y"])
    layout: dict[str, Any] = {
        "height": 260,
        "margin": {"l": 64, "r": 16, "t": 34, "b": 36},
        "hovermode": "x unified",
        "showlegend": False,
        # The heading is HTML above the plot rather than a Plotly title: it has to
        # carry a sentence of explanation and a direction badge, and a chart title
        # is one line of unstyled text.
        "xaxis": {"title": {"text": "turn"}, "automargin": True},
        "yaxis": {
            "automargin": True,
            "tickformat": ",.0f" if money else "~g",
            "tickprefix": "£" if money else "",
            "rangemode": "normal" if negative else "tozero",
        },
    }
    badge = (
        f'<span class="want want-{want or "flat"}">{_escape(WANT_LABELS[want])}</span>'
    )
    return (
        '<div class="panel">'
        f'<h3 class="panel-title">{_escape(title)} {badge}</h3>'
        f'<p class="panel-blurb">{_escape(blurb)}</p>'
        + _plot(traces, layout, height=240)
        + "</div>"
    )


def _legend(episodes: Sequence[EpisodeLine], colours: dict[str, str]) -> str:
    """A legend that controls all nineteen plots at once.

    Plotly gives every chart its own legend, and clicking one hides a line on
    that chart only -- which is the opposite of what you want here. The question
    is "what does everything look like without this run", and answering it by
    clicking through nineteen legends is not answering it.

    So the legend lives outside the plots: clicking a model hides every episode
    of it everywhere, clicking one episode hides just that line everywhere.
    """
    groups = []
    for model, colour in colours.items():
        mine = sorted(
            (episode for episode in episodes if episode.model == model),
            key=lambda episode: (episode.scenario_id, episode.seed),
        )
        seeds = "".join(
            "<li>"
            f'<button type="button" class="legend-item legend-seed" '
            f'data-trace="{_escape(episode.label)}" aria-pressed="true">'
            f'<span class="swatch" style="background:{_escape(colour)}"></span>'
            f"{_escape(episode.scenario_id)} · seed {episode.seed}"
            f'{" <em>running</em>" if episode.in_flight else ""}'
            "</button></li>"
            for episode in mine
        )
        groups.append(
            '<li class="legend-group">'
            f'<button type="button" class="legend-item legend-model" '
            f'data-model="{_escape(model)}" aria-pressed="true">'
            f'<span class="swatch" style="background:{_escape(colour)}"></span>'
            f"<strong>{_escape(model)}</strong> "
            f'<span class="muted small">{len(mine)} episode(s)</span>'
            "</button>"
            f'<ul class="legend-seeds">{seeds}</ul>'
            "</li>"
        )
    return (
        '<p class="muted small">Click a model to hide it on every plot; click one '
        "episode to hide just that line.</p>"
        f'<ul class="legend">{"".join(groups)}</ul>'
        + _legend_script()
    )


def _legend_script() -> str:
    """Toggle traces by name across every plot on the page.

    Traces are matched on their name, which is the episode's label, so this needs
    no index bookkeeping between Python and the browser -- the one thing that
    would silently rot as panels are added or dropped.
    """
    return """<script>
(function () {
  var hidden = Object.create(null);
  function plots() { return document.querySelectorAll('.js-plotly-plot'); }
  function apply() {
    plots().forEach(function (node) {
      if (!node.data) return;
      var indices = [], visible = [];
      node.data.forEach(function (trace, index) {
        indices.push(index);
        visible.push(hidden[trace.name] ? 'legendonly' : true);
      });
      if (indices.length) Plotly.restyle(node, {visible: visible}, indices);
    });
  }
  function labelsFor(button) {
    if (button.dataset.trace) return [button.dataset.trace];
    var model = button.dataset.model;
    return Array.prototype.map.call(
      document.querySelectorAll('.legend-seed'), function (seed) { return seed.dataset.trace; }
    ).filter(function (label) { return label.indexOf(model + ' \\u00b7 ') === 0; });
  }
  function paint() {
    document.querySelectorAll('.legend-item').forEach(function (button) {
      var labels = labelsFor(button);
      var off = labels.length > 0 && labels.every(function (l) { return hidden[l]; });
      button.setAttribute('aria-pressed', off ? 'false' : 'true');
      button.classList.toggle('is-off', off);
    });
  }
  document.addEventListener('click', function (event) {
    var button = event.target.closest ? event.target.closest('.legend-item') : null;
    if (!button) return;
    var labels = labelsFor(button);
    var turningOff = labels.some(function (label) { return !hidden[label]; });
    labels.forEach(function (label) {
      if (turningOff) { hidden[label] = true; } else { delete hidden[label]; }
    });
    paint();
    apply();
  });
})();
</script>"""


def _runs_table(episodes: Sequence[EpisodeLine]) -> str:
    rows = []
    for episode in sorted(episodes, key=lambda e: (e.model, e.scenario_id, e.seed)):
        rows.append(
            "<tr>"
            f"<td>{_escape(episode.model)}</td>"
            f"<td>{_escape(episode.provider)}</td>"
            f"<td>{_escape(episode.scenario_id)}</td>"
            f"<td>{episode.seed}</td>"
            f"<td>{episode.turns}{' <em>so far</em>' if episode.in_flight else ''}</td>"
            f"<td>{_escape(_money(episode.company_value))}</td>"
            f"<td><code>{_escape(episode.protocol_version)}</code></td>"
            f"<td><code>{_escape(episode.agent_digest[:8] or '—')}</code></td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Model</th><th>Provider</th><th>Scenario</th><th>Seed</th>"
        "<th>Turns</th><th>Final value</th><th>Protocol</th><th>Agent</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _comparability(episodes: Sequence[EpisodeLine]) -> str:
    protocols = sorted({episode.protocol_version for episode in episodes})
    digests = sorted({episode.agent_digest for episode in episodes if episode.agent_digest})
    notes = []
    if len(protocols) > 1:
        notes.append(
            "<p class=\"warning\"><strong>These runs do not share a protocol "
            f"version</strong> ({', '.join(_escape(p) for p in protocols)}). The "
            "observation changed shape between them, so an episode from one was "
            "planned against a different game from an episode of the other. Lines "
            "from different protocol versions are drawn together here because that "
            "is what was asked for, but a difference between them is not evidence "
            "about a model.</p>"
        )
    if len(digests) > 1:
        notes.append(
            "<p class=\"warning\"><strong>These runs do not share an agent "
            "configuration.</strong> Memory mode, prompt version, retry policy or "
            "action limits differ, so a difference between them is not attributable "
            "to the model alone.</p>"
        )
    return "".join(notes)


#: Most frames any one episode contributes to the replay. Above this they are
#: sampled evenly: the pictures are inlined so the page opens from disk, and a
#: hundred-turn episode at 4.5kB a frame is half a megabyte of one company.
MAX_REPLAY_FRAMES = 60


def _replay(episodes: Sequence[EpisodeLine]) -> str:
    """The map of every episode at the same turn, side by side, playable.

    OpenTTD draws these itself -- ``screenshot minimap``, one pixel per tile --
    so this is the game's own picture of the world rather than the harness's
    impression of it.

    One slider drives every episode at once, because the question is what two
    models had built by the same month. Separate players, each at its own turn,
    would answer a question nobody asked.
    """
    import base64

    reels: list[dict[str, Any]] = []
    for episode in sorted(episodes, key=lambda e: (e.model, e.scenario_id, e.seed)):
        frames = episode.frames()
        if not frames:
            continue
        if len(frames) > MAX_REPLAY_FRAMES:
            step = len(frames) / MAX_REPLAY_FRAMES
            frames = [frames[int(index * step)] for index in range(MAX_REPLAY_FRAMES)]
        reels.append({
            "label": episode.label,
            "turns": [int(path.parent.name.split("-")[-1]) for path in frames],
            "images": [
                "data:image/png;base64,"
                + base64.b64encode(path.read_bytes()).decode("ascii")
                for path in frames
            ],
        })
    if not reels:
        return ""

    longest = max(len(reel["images"]) for reel in reels)
    cards = "".join(
        '<figure class="reel">'
        f'<img alt="map for {_escape(reel["label"])}" data-reel="{index}">'
        f'<figcaption>{_escape(reel["label"])}'
        '<span class="reel-turn muted small"></span></figcaption>'
        "</figure>"
        for index, reel in enumerate(reels)
    )
    payload = json.dumps(reels, separators=(",", ":"))
    return (
        "<h2>Buildout</h2>"
        '<p class="muted">Every episode\'s map at the same turn, as OpenTTD draws '
        "it: one pixel per tile, water blue, towns and industries picked out. Watch "
        "the network appear. Episodes that ended earlier hold on their last frame."
        "</p>"
        '<div class="replay-controls">'
        '<button type="button" id="replay-play" aria-pressed="false">▶ Play</button>'
        f'<input type="range" id="replay-turn" min="0" max="{longest - 1}" value="0" '
        'aria-label="turn">'
        '<span id="replay-label" class="muted small"></span>'
        "</div>"
        f'<div class="reels">{cards}</div>'
        f"<script>window.benchReels={payload};</script>"
        + _replay_script()
    )


def _replay_script() -> str:
    return """<script>
(function () {
  var reels = window.benchReels || [];
  if (!reels.length) return;
  var slider = document.getElementById('replay-turn');
  var play = document.getElementById('replay-play');
  var label = document.getElementById('replay-label');
  var timer = null;

  function show(index) {
    reels.forEach(function (reel, position) {
      var image = document.querySelector('img[data-reel="' + position + '"]');
      if (!image) return;
      // An episode that ended earlier holds its last frame rather than
      // disappearing, so the grid does not reflow as runs of different
      // lengths play out.
      var at = Math.min(index, reel.images.length - 1);
      image.src = reel.images[at];
      var caption = image.parentNode.querySelector('.reel-turn');
      if (caption) {
        caption.textContent = ' — turn ' + reel.turns[at] +
          (index > reel.images.length - 1 ? ' (ended)' : '');
      }
    });
    label.textContent = 'frame ' + (index + 1) + ' of ' + (Number(slider.max) + 1);
  }

  function stop() {
    if (timer) { clearInterval(timer); timer = null; }
    play.textContent = '▶ Play';
    play.setAttribute('aria-pressed', 'false');
  }

  slider.addEventListener('input', function () { stop(); show(Number(slider.value)); });
  play.addEventListener('click', function () {
    if (timer) { stop(); return; }
    if (Number(slider.value) >= Number(slider.max)) slider.value = 0;
    play.textContent = '❚❚ Pause';
    play.setAttribute('aria-pressed', 'true');
    timer = setInterval(function () {
      var next = Number(slider.value) + 1;
      if (next > Number(slider.max)) { stop(); return; }
      slider.value = next;
      show(next);
    }, 450);
  });
  show(0);
})();
</script>"""


def render_comparison(episodes: Sequence[EpisodeLine]) -> str:
    """The whole comparison page, as one self-contained HTML document."""
    if not episodes:
        body = "<h1>Run comparison</h1><p class=\"muted\">No runs found.</p>"
        return _document(body)

    colours = _colours(episodes)
    panels = "".join(
        _panel(key, title, money, want, blurb, episodes, colours)
        for key, title, money, want, blurb in PANELS
    )
    models = len(colours)
    running = sum(1 for episode in episodes if episode.in_flight)
    still_running = (
        '<p class="warning"><strong>'
        f"{running} of these episode(s) are still being played.</strong> Their lines "
        "stop where the run has got to, which is not the same as a company that "
        "stopped growing there — do not read the right-hand end of a running line "
        "as a result.</p>"
    ) if running else ""
    body = (
        "<h1>Run comparison</h1>"
        f'<p class="muted">{len(episodes)} episode(s) across {models} model(s). '
        "One line per episode; every episode of a model is drawn the same, so a "
        "band of one colour is that model's spread. Hover names an episode; the "
        "legend hides one. Drag on any plot to zoom, double-click to reset.</p>"
        + still_running
        + _comparability(episodes)
        + _legend(episodes, colours)
        + f'<div class="panels">{panels}</div>'
        + _replay(episodes)
        + "<h2>Runs</h2>"
        + _runs_table(episodes)
    )
    return _document(body)


def _document(body: str) -> str:
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>OpenTTD-Bench — run comparison</title>"
        + style_tag()
        + "<style>"
        ".panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:1rem}"
        ".panel{border:1px solid var(--rule);border-radius:8px;padding:.6rem .5rem .25rem}"
        ".panel-title{margin:0 0 .2rem;font-size:.95rem;display:flex;align-items:baseline;gap:.5rem;flex-wrap:wrap}"
        ".panel-blurb{margin:0 0 .35rem;font-size:.78rem;line-height:1.35;color:var(--text-muted,#6b6560)}"
        ".want{font-size:.68rem;font-weight:600;letter-spacing:.02em;padding:.1rem .4rem;border-radius:999px;white-space:nowrap;border:1px solid currentColor;opacity:.8}"
        ".want-up{color:#2e8b6f}"
        ".want-down{color:#c2483f}"
        ".want-flat{color:var(--text-muted,#6b6560);opacity:.6}"
        ".reels{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.8rem;margin:.5rem 0}"
        ".reel{margin:0}"
        ".reel img{width:100%;image-rendering:pixelated;border:1px solid var(--rule);border-radius:4px;background:var(--surface,#fff);aspect-ratio:1}"
        ".reel figcaption{font-size:.78rem;margin-top:.25rem}"
        ".replay-controls{display:flex;align-items:center;gap:.75rem;margin:.5rem 0}"
        ".replay-controls input[type=range]{flex:1;max-width:32rem}"
        ".replay-controls button{font:inherit;padding:.25rem .7rem;border-radius:5px;border:1px solid var(--rule);background:none;color:inherit;cursor:pointer}"
        ".legend{list-style:none;padding:0;display:flex;flex-wrap:wrap;"
        "gap:.5rem 1.5rem;margin:1rem 0}"
        ".legend-group{display:flex;flex-direction:column;gap:.15rem}"
        ".legend-seeds{list-style:none;padding:0 0 0 1.1rem;margin:0}"
        ".legend-item{display:flex;align-items:center;gap:.45rem;background:none;"
        "border:0;padding:.15rem .3rem;border-radius:5px;cursor:pointer;"
        "font:inherit;color:inherit;text-align:left;width:100%}"
        ".legend-item:hover{background:var(--surface-alt,rgba(127,127,127,.12))}"
        ".legend-item:focus-visible{outline:2px solid currentColor;outline-offset:1px}"
        # A hidden run stays legible rather than vanishing: it is still a run you
        # can click back on, and it should read as switched off, not as absent.
        ".legend-item.is-off{opacity:.42}"
        ".legend-item.is-off .swatch{background:transparent!important;"
        "box-shadow:inset 0 0 0 2px currentColor}"
        ".swatch{width:.9rem;height:.9rem;border-radius:3px;display:inline-block;"
        "flex:0 0 auto}"
        "</style>"
        # In the head, not at the end of the body: each chart emits an inline
        # script that registers itself as the body is parsed, so the registry has
        # to exist before any of them or nothing is ever drawn.
        + chart_library_tag()
        + '</head><body><div class="wrap">'
        + body
        + "</div></body></html>"
    )


def collect(directories: Iterable[str | Path]) -> list[EpisodeLine]:
    """Every episode under the given directories, finished or still playing."""
    episodes: list[EpisodeLine] = []
    for directory in directories:
        root = Path(directory)
        for path in discover(root):
            episodes.extend(load_episodes(path))
        for run_dir in discover_in_flight(root):
            episodes.extend(load_in_flight(run_dir))
    return episodes


def build_comparison(
    *results_dirs: str | Path, output: str | Path | None = None
) -> Path:
    """Read every run under the given directories and write one comparison page.

    Several directories rather than one because the runs you want side by side are
    not always filed together -- an archive of finished runs and a scratch
    directory holding the ones still playing, for instance.
    """
    roots = [Path(directory) for directory in results_dirs] or [Path(".")]
    episodes = collect(roots)
    destination = Path(output) if output else roots[0] / "compare.html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Written to one side and moved into place, because several runs rebuild this
    # after every turn and they run at the same time. A plain write leaves a
    # window where the file on disk is half a page, and a browser that reloads
    # into it shows a broken one.
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.part")
    temporary.write_text(render_comparison(episodes), encoding="utf-8")
    os.replace(temporary, destination)
    return destination
