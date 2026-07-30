"""A stub environment for testing harness plumbing.

This is **not** a game and must never grow into one. It exists so the runner,
artefact writer, prompt builder, memory and parse-repair paths can be tested in
milliseconds without launching OpenTTD. It knows no rules: it accepts anything
whose tile is on its small map, rejects anything else with a fixed message, and
moves a counter forward when time advances.

The moment this file starts modelling cargo, money or track, delete the addition.
A second implementation of the game is how the harness ends up asserting
behaviour that the real thing does not have.
"""

from __future__ import annotations

from typing import Any

from benchmark.env import ActionOutcome, TurnReport

WIDTH = HEIGHT = 16


class StubEnvironment:
    """Enough of an environment to exercise the harness, and nothing more."""

    name = "stub"
    validates_actions = True

    def __init__(self, **options: Any) -> None:
        self.options = options
        self._turn = 0
        self._cash = 100_000
        self._scenario: Any = None
        self._total_turns = 4
        self.applied: list[dict[str, Any]] = []

    def reset(self, scenario: Any, seed: int) -> dict[str, Any]:
        self._scenario = scenario
        self._turn = 0
        self._cash = 100_000
        self._total_turns = int(getattr(scenario, "params", {}).get("turns", 4))
        self.applied = []
        return self.observe()

    def observe(self) -> dict[str, Any]:
        return {
            "protocol_version": "1",
            "turn": self._turn,
            "turns_remaining": max(0, self._total_turns - self._turn),
            "date": f"1950-{min(12, self._turn + 1):02d}-01",
            "days_per_turn": 30,
            "cash": self._cash,
            "loan": 0,
            "max_loan": 300_000,
            "company_value": self._cash,
            "net_worth": self._cash,
            "revenue_last_turn": 0,
            "costs_last_turn": 0,
            "profit_last_turn": 0,
            "map": {
                "width": WIDTH,
                "height": HEIGHT,
                "terrain": ["F" * WIDTH for _ in range(HEIGHT)],
                "terrain_codes": {"F": "FLAT", "W": "WATER"},
            },
            "goal": getattr(self._scenario, "goal", ""),
            "vehicles": [],
            "stations": [],
            "depots": [],
            "industries": [],
            "towns": [],
            "competitors": [],
            "available_engines": [],
            "terrain_legend": {"F": "FLAT"},
            "recent_events": [],
        }

    def apply(self, action: dict[str, Any]) -> ActionOutcome:
        self.applied.append(action)
        if action.get("action") == "TakeLoan":
            self._cash += int(action.get("amount", 0))
            return ActionOutcome.accepted()
        tile = action.get("tile") or action.get("from")
        if isinstance(tile, list) and not (0 <= tile[0] < WIDTH and 0 <= tile[1] < HEIGHT):
            return ActionOutcome.rejected(f"tile {tile} is outside the map")
        return ActionOutcome.accepted()

    def advance(self) -> TurnReport:
        self._turn += 1
        done = self._turn >= self._total_turns
        return TurnReport(done=done, termination_reason="turn_limit" if done else "")

    def close(self) -> None:
        pass

    def version_info(self) -> dict[str, str]:
        return {"environment": self.name, "protocol_version": "1"}

    @property
    def turn_index(self) -> int:
        return self._turn

    @property
    def game_date(self) -> str:
        return f"1950-{min(12, self._turn + 1):02d}-01"

    def financial_snapshot(self) -> dict[str, Any]:
        return {
            "cash": self._cash,
            "loan": 0,
            "company_value": self._cash,
            "net_worth": self._cash,
            "revenue": 0,
            "costs": 0,
            "profit": 0,
            "revenue_total": 0,
            "costs_total": 0,
            "interest_total": 0,
        }

    def logistics_snapshot(self) -> dict[str, Any]:
        return {"vehicles": 0, "idle_vehicles": 0, "station_ratings": {},
                "cargo_delivered": {}, "units_delivered": 0}

    def infrastructure_snapshot(self) -> dict[str, Any]:
        return {"stations": 0, "station_names": []}
