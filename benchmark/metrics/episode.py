"""The recorded-episode data structures every metric reads.

These are a faithful, lossless view of what was written to disk, so a metric
computed live during a run and the same metric recomputed later from
``turns/*/turn.json`` produce identical numbers. That property is what makes the
"anyone can derive their own analyses" promise real rather than aspirational.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass(frozen=True)
class TurnData:
    """Everything recorded about one turn."""

    turn: int
    date: str
    #: Snapshots taken from the environment after the turn advanced.
    financial: dict[str, Any] = field(default_factory=dict)
    logistics: dict[str, Any] = field(default_factory=dict)
    infrastructure: dict[str, Any] = field(default_factory=dict)
    #: One record per proposed action, including rejections.
    actions: tuple[dict[str, Any], ...] = ()
    #: Machine-readable world events from the environment.
    events: tuple[dict[str, Any], ...] = ()
    #: The agent's declared plan for this turn.
    plan_goals: tuple[str, ...] = ()
    plan_horizon: int = 0
    notes: str = ""
    thoughts: str = ""
    #: Provider usage and cost for this turn.
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    latency_ms: int = 0
    prompt_chars: int = 0
    response_chars: int = 0
    #: Number of provider calls this turn, including parse-repair retries.
    provider_calls: int = 1
    #: Whether the final response parsed successfully.
    parse_ok: bool = True
    parse_error: str = ""

    @property
    def year(self) -> int:
        try:
            return int(self.date.split("-", 1)[0])
        except (ValueError, IndexError):
            return 0

    @property
    def accepted_actions(self) -> list[dict[str, Any]]:
        return [record for record in self.actions if record.get("accepted")]

    @property
    def rejected_actions(self) -> list[dict[str, Any]]:
        return [record for record in self.actions if not record.get("accepted")]

    @property
    def mutating_action_names(self) -> list[str]:
        """Names of accepted actions that changed the world."""
        return [
            str(record["action"].get("action"))
            for record in self.accepted_actions
            if str(record["action"].get("action")) != "SkipTurn"
        ]

    @property
    def profit(self) -> int:
        return int(self.financial.get("profit", 0))

    @property
    def company_value(self) -> int:
        return int(self.financial.get("company_value", 0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "date": self.date,
            "financial": self.financial,
            "logistics": self.logistics,
            "infrastructure": self.infrastructure,
            "actions": list(self.actions),
            "events": list(self.events),
            "plan_goals": list(self.plan_goals),
            "plan_horizon": self.plan_horizon,
            "notes": self.notes,
            "thoughts": self.thoughts,
            "usage": self.usage,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "prompt_chars": self.prompt_chars,
            "response_chars": self.response_chars,
            "provider_calls": self.provider_calls,
            "parse_ok": self.parse_ok,
            "parse_error": self.parse_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TurnData":
        return cls(
            turn=int(data["turn"]),
            date=str(data.get("date", "")),
            financial=dict(data.get("financial") or {}),
            logistics=dict(data.get("logistics") or {}),
            infrastructure=dict(data.get("infrastructure") or {}),
            actions=tuple(data.get("actions") or ()),
            events=tuple(data.get("events") or ()),
            plan_goals=tuple(data.get("plan_goals") or ()),
            plan_horizon=int(data.get("plan_horizon") or 0),
            notes=str(data.get("notes", "")),
            thoughts=str(data.get("thoughts", "")),
            usage=dict(data.get("usage") or {}),
            cost_usd=float(data.get("cost_usd", 0.0)),
            latency_ms=int(data.get("latency_ms", 0)),
            prompt_chars=int(data.get("prompt_chars", 0)),
            response_chars=int(data.get("response_chars", 0)),
            provider_calls=int(data.get("provider_calls", 1)),
            parse_ok=bool(data.get("parse_ok", True)),
            parse_error=str(data.get("parse_error", "")),
        )


@dataclass(frozen=True)
class EpisodeData:
    """One complete (scenario, seed) episode."""

    scenario_id: str
    scenario_family: str
    seed: int
    turns: tuple[TurnData, ...]
    #: Why the episode ended: ``turn_limit``, ``bankrupt``, ``error``.
    termination_reason: str = "turn_limit"
    #: Starting figures, so growth metrics have a baseline.
    initial_financial: dict[str, Any] = field(default_factory=dict)
    scenario_params: dict[str, Any] = field(default_factory=dict)
    wall_time_seconds: float = 0.0
    #: Set when the episode ended because the harness failed.
    error: str = ""

    # -- convenience -------------------------------------------------------

    @property
    def turn_count(self) -> int:
        return len(self.turns)

    @property
    def final(self) -> TurnData:
        """The last recorded turn, or an empty turn for a zero-length episode.

        Returning a neutral turn rather than raising means every metric can be
        written without a length guard, and a failed episode still produces a full
        row of zeros instead of a hole in the aggregate.
        """
        return self.turns[-1] if self.turns else TurnData(turn=0, date="")

    @property
    def first(self) -> TurnData:
        return self.turns[0] if self.turns else TurnData(turn=0, date="")

    @property
    def start_company_value(self) -> int:
        return int(self.initial_financial.get("company_value", 0))

    @property
    def start_cash(self) -> int:
        return int(self.initial_financial.get("cash", 0))

    @property
    def years_elapsed(self) -> float:
        """In-game years covered, from the scenario's own turn geometry."""
        days_per_turn = int(self.scenario_params.get("days_per_turn", 30))
        return max(1e-9, self.turn_count * days_per_turn / 360.0)

    def series(self, section: str, key: str) -> list[float]:
        """A per-turn series from one snapshot section."""
        out: list[float] = []
        for turn in self.turns:
            source = getattr(turn, section, {}) or {}
            try:
                out.append(float(source.get(key, 0) or 0))
            except (TypeError, ValueError):
                out.append(0.0)
        return out

    def all_actions(self) -> Iterable[dict[str, Any]]:
        for turn in self.turns:
            yield from turn.actions

    def all_events(self) -> Iterable[dict[str, Any]]:
        for turn in self.turns:
            yield from turn.events

    def events_of_type(self, event_type: str) -> list[tuple[int, dict[str, Any]]]:
        """Every event of a given type, paired with the turn index it occurred on."""
        found: list[tuple[int, dict[str, Any]]] = []
        for turn in self.turns:
            for event in turn.events:
                if event.get("type") == event_type:
                    found.append((turn.turn, event))
        return found

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "scenario_family": self.scenario_family,
            "seed": self.seed,
            "termination_reason": self.termination_reason,
            "initial_financial": self.initial_financial,
            "scenario_params": self.scenario_params,
            "wall_time_seconds": self.wall_time_seconds,
            "error": self.error,
            "turns": [turn.to_dict() for turn in self.turns],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpisodeData":
        return cls(
            scenario_id=str(data["scenario_id"]),
            scenario_family=str(data.get("scenario_family", "")),
            seed=int(data["seed"]),
            turns=tuple(TurnData.from_dict(item) for item in data.get("turns") or ()),
            termination_reason=str(data.get("termination_reason", "turn_limit")),
            initial_financial=dict(data.get("initial_financial") or {}),
            scenario_params=dict(data.get("scenario_params") or {}),
            wall_time_seconds=float(data.get("wall_time_seconds", 0.0)),
            error=str(data.get("error", "")),
        )


# -- small statistical helpers used across metric modules -------------------


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: list[float]) -> float:
    """Population standard deviation; zero for fewer than two values."""
    if len(values) < 2:
        return 0.0
    average = mean(values)
    return (sum((value - average) ** 2 for value in values) / len(values)) ** 0.5


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if denominator else default


def deltas(values: list[float]) -> list[float]:
    """Turn-over-turn differences."""
    return [second - first for first, second in zip(values, values[1:])]


#: Per-turn series carried in the run summary and drawn by the reports, as
#: ``name -> (snapshot, key)`` where snapshot is the :class:`TurnData` attribute.
#: Kept to what actually moves over an episode, because every entry is stored for
#: every turn of every episode.
SERIES_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("cash", "financial", "cash"),
    ("company_value", "financial", "company_value"),
    ("net_worth", "financial", "net_worth"),
    ("loan", "financial", "loan"),
    ("revenue", "financial", "revenue"),
    ("costs", "financial", "costs"),
    ("profit", "financial", "profit"),
    ("vehicles", "logistics", "vehicles"),
    ("idle_vehicles", "logistics", "idle_vehicles"),
    ("units_delivered", "logistics", "units_delivered"),
    ("cargo_waiting", "logistics", "cargo_waiting"),
    ("towns_served", "logistics", "towns_served"),
    ("industries_connected", "logistics", "industries_connected"),
    ("stations", "infrastructure", "stations"),
    ("depots", "infrastructure", "depots"),
    ("road_tiles", "infrastructure", "road_tiles"),
    ("rail_tiles", "infrastructure", "rail_tiles"),
)


def turn_series(episode: "EpisodeData") -> dict[str, list[float]]:
    """Per-turn values for the reports' time-series charts.

    Lives here rather than in the runner because two things need it: the runner,
    which stores it in the run summary so a report can be re-rendered from the
    summary alone, and the comparison page, which builds it from turn artefacts
    for a run that has not finished and so has no summary yet. A second copy of
    this would be two definitions of what the charts mean.
    """
    series: dict[str, list[float]] = {name: [] for name, _, _ in SERIES_FIELDS}
    series["turn"] = []
    series["actions_proposed"] = []
    series["actions_rejected"] = []

    for turn in episode.turns:
        series["turn"].append(float(turn.turn))
        for name, snapshot, key in SERIES_FIELDS:
            values = getattr(turn, snapshot, None) or {}
            series[name].append(float(values.get(key, 0) or 0))
        series["actions_proposed"].append(float(len(turn.actions)))
        series["actions_rejected"].append(
            float(sum(1 for record in turn.actions if not record.get("accepted")))
        )
    return series
