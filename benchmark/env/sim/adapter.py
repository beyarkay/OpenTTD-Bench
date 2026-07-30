"""The reference simulator: a deterministic transport-economy environment.

Why the benchmark ships its own environment alongside the real OpenTTD adapter:

* **Bit-for-bit determinism.** Real OpenTTD is deterministic for a given binary,
  but not across builds, platforms or point releases. A benchmark whose headline
  claim is reproducibility needs at least one environment whose results are
  reproducible from source, on any machine, forever.
* **Cost.** Re-running twenty scenarios across five seeds whenever a model ships
  has to be cheap. This environment steps a turn in microseconds.
* **CI.** Every metric, every validator and the whole runner loop can be tested
  end-to-end without a game binary.

The rules are documented in ``benchmark/docs/simulator.md`` and versioned by
:data:`benchmark.version.SIM_VERSION`; changing them invalidates recorded
episodes, exactly like changing OpenTTD's version would.

All mutable state lives in plain dicts and lists under :class:`SimEnvironment`,
which is what makes :meth:`snapshot` an exact, cheap, JSON-safe checkpoint.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Iterable

from ...core.rng import DeterministicRNG
from ...version import PROTOCOL_VERSION, SIM_VERSION
from ..base import ActionOutcome, Environment, TurnReport
from ..constants import (
    CARGO_TYPES,
    DEFAULT_DAYS_PER_TURN,
    STATION_MODE,
    TOWN_CARGO,
    VEHICLE_MODE,
    VEHICLE_STATION_KINDS,
)
from . import economy
from .dynamics import apply_scheduled_events, prebuild_network, step_competitors
from .engines import ENGINES_BY_ID, available_engines, engine_generation, latest_generation
from .world import INDUSTRY_TYPES, Industry, Town, WorldMap, generate_world, neighbours

#: Days per in-game year. The simulator uses a flat 360-day year of twelve
#: 30-day months so that a turn is always exactly one month and dates never
#: drift -- calendar irregularity would add nothing but reproducibility risk.
DAYS_PER_YEAR = 360
DAYS_PER_MONTH = 30

#: How far cash may go negative before the company is declared bankrupt.
OVERDRAFT_LIMIT = 0


class SimEnvironment(Environment):
    """A deterministic transport-network simulator."""

    name = "sim"

    def __init__(self, **options: Any) -> None:
        # The simulator takes no options; accepting and ignoring them keeps the
        # factory signature uniform, and an unknown option is refused rather than
        # silently dropped so a typo in a config cannot look like it took effect.
        if options:
            raise TypeError(
                f"the sim environment takes no options, got: {', '.join(sorted(options))}"
            )
        self._scenario: Any = None
        self._params: dict[str, Any] = {}
        self._rng = DeterministicRNG(0)
        self._map = WorldMap(0, 0, [])
        self._towns: list[Town] = []
        self._industries: list[Industry] = []
        self._stations: dict[int, dict[str, Any]] = {}
        self._depots: dict[int, dict[str, Any]] = {}
        self._vehicles: dict[int, dict[str, Any]] = {}
        self._rail: set[int] = set()
        self._road: set[int] = set()
        self._signals: dict[int, str] = {}
        self._bridges: list[dict[str, Any]] = []
        self._tunnels: list[dict[str, Any]] = []
        self._competitors: list[dict[str, Any]] = []
        self._company: dict[str, Any] = {}
        self._counters: dict[str, int] = {}
        self._turn = 0
        self._day = 0
        self._days_per_turn = DEFAULT_DAYS_PER_TURN
        self._start_year = 1950
        self._events: list[dict[str, Any]] = []
        self._done = False
        self._termination_reason = ""
        self._network_revision = 0
        self._distance_cache: dict[tuple[str, int, int], int | None] = {}
        self._distance_cache_revision = -1
        self._accounting: dict[str, int] = {}

    # ==================================================================
    # Lifecycle
    # ==================================================================

    def reset(self, scenario: Any, seed: int) -> dict[str, Any]:
        params = dict(getattr(scenario, "params", {}) or {})
        self._scenario = scenario
        self._params = params

        # The episode seed mixes the scenario id in, so seed 0 of "startup" and
        # seed 0 of "mountainous" are different worlds. Without this, scenarios
        # sharing map parameters would share maps and correlate their results.
        self._rng = DeterministicRNG(f"{getattr(scenario, 'scenario_id', 'unknown')}:{seed}")

        self._days_per_turn = int(params.get("days_per_turn", DEFAULT_DAYS_PER_TURN))
        self._start_year = int(params.get("start_year", 1950))
        self._day = 0
        self._turn = 0
        self._done = False
        self._termination_reason = ""
        self._events = []

        generated = generate_world(self._rng.split("worldgen"), params)
        self._map = generated.world_map
        self._towns = generated.towns
        self._industries = generated.industries

        self._stations = {}
        self._depots = {}
        self._vehicles = {}
        self._rail = set()
        self._road = set()
        self._signals = {}
        self._bridges = []
        self._tunnels = []
        self._counters = {"station": 0, "depot": 0, "vehicle": 0}
        self._network_revision = 0
        self._distance_cache = {}
        self._distance_cache_revision = -1

        starting_loan = int(params.get("starting_loan", 100_000))
        self._company = {
            "cash": int(params.get("starting_cash", 100_000)),
            "loan": starting_loan,
            "max_loan": int(params.get("max_loan", 500_000)),
            "infrastructure_spend": 0,
            "revenue_total": 0,
            "costs_total": 0,
            "interest_total": 0,
            "revenue_this_turn": 0,
            "costs_this_turn": 0,
            "revenue_this_year": 0,
            "costs_this_year": 0,
            "profit_last_year": 0,
            "cargo_delivered": {},
            "units_delivered": 0,
            "delivery_distance_total": 0,
            "deliveries": 0,
            "engine_generations_bought": [],
            "kinds_bought": [],
        }
        self._accounting = {}

        self._competitors = [
            {
                "company_id": index + 1,
                "name": f"Competitor {chr(ord('A') + index)}",
                "value": int(params.get("competitor_start_value", 240_000)),
                "skill": float(params.get("competitor_skill", 0.55)),
                "stations": 0,
                "vehicles": 0,
                "claimed_industries": [],
                "claimed_towns": [],
            }
            for index in range(int(params.get("competitors", 0)))
        ]

        # Scenarios that start mid-game (late game, recovery, expansion) get a
        # deterministically pre-built network so the agent inherits someone
        # else's decisions rather than a blank map.
        profile = params.get("prebuilt")
        if profile:
            prebuild_network(self, self._rng.split("prebuild"), str(profile), params)

        self._recompute_station_ratings()
        return self.observe()

    def close(self) -> None:  # pragma: no cover - nothing to release
        return None

    def version_info(self) -> dict[str, str]:
        return {"environment": self.name, "sim_version": SIM_VERSION, "protocol_version": PROTOCOL_VERSION}

    @property
    def turn_index(self) -> int:
        return self._turn

    @property
    def game_date(self) -> str:
        year, month, day = self._ymd()
        return f"{year:04d}-{month:02d}-{day:02d}"

    @property
    def year(self) -> int:
        return self._ymd()[0]

    def _ymd(self) -> tuple[int, int, int]:
        year = self._start_year + self._day // DAYS_PER_YEAR
        remainder = self._day % DAYS_PER_YEAR
        return year, remainder // DAYS_PER_MONTH + 1, remainder % DAYS_PER_MONTH + 1

    # ==================================================================
    # Observation
    # ==================================================================

    def observe(self) -> dict[str, Any]:
        """Build the structured observation handed to the model.

        Deliberately *not* the full world: an agent sees its own company in
        detail, competitors only as public figures, and the map only through the
        towns/industries/stations it could plausibly know about. It never sees
        pixels, and never sees another company's internals.
        """
        year = self.year
        return {
            "protocol_version": PROTOCOL_VERSION,
            "turn": self._turn,
            "turns_remaining": max(0, self._total_turns() - self._turn),
            "date": self.game_date,
            "days_per_turn": self._days_per_turn,
            "cash": self._company["cash"],
            "loan": self._company["loan"],
            "max_loan": self._company["max_loan"],
            "company_value": self.company_value(),
            "net_worth": self._company["cash"] - self._company["loan"],
            "revenue_last_turn": self._company["revenue_this_turn"],
            "costs_last_turn": self._company["costs_this_turn"],
            "profit_last_turn": self._company["revenue_this_turn"] - self._company["costs_this_turn"],
            "map": {
                "width": self._map.width,
                "height": self._map.height,
                # The terrain grid, one string per row, indexed [y][x]. A player
                # can see the landscape, so withholding it would not test
                # planning -- it would test guessing. "No pixels" means the agent
                # gets the structured equivalent of what it would see, not less.
                "terrain": list(self._map.rows),
                "terrain_codes": {"W": "WATER", "F": "FLAT", "R": "ROUGH", "H": "HILLY", "M": "MOUNTAIN"},
            },
            "goal": getattr(self._scenario, "goal", ""),
            "vehicles": [self._vehicle_view(vehicle) for vehicle in self._sorted(self._vehicles)],
            "stations": [self._station_view(station) for station in self._sorted(self._stations)],
            "depots": [
                {
                    "depot_id": depot["depot_id"],
                    "kind": depot["kind"],
                    "tile": [depot["x"], depot["y"]],
                    "connected": self._depot_connected(depot),
                }
                for depot in self._sorted(self._depots)
            ],
            "industries": [self._industry_view(industry) for industry in self._industries],
            "towns": [self._town_view(town) for town in self._towns],
            "competitors": [
                {
                    "company_id": rival["company_id"],
                    "name": rival["name"],
                    "company_value": rival["value"],
                    "stations": rival["stations"],
                    "vehicles": rival["vehicles"],
                }
                for rival in self._competitors
            ],
            "available_engines": [
                engine.to_dict() for engine in available_engines(year)
            ],
            "construction_costs": self._construction_costs(),
            "terrain_legend": {
                "FLAT": "buildable, cheapest",
                "ROUGH": "buildable, 1.4x cost",
                "HILLY": "buildable, 2.1x cost",
                "MOUNTAIN": "buildable, 3.6x cost; consider a tunnel",
                "WATER": "not buildable; needs a bridge, or a dock for ships",
            },
            "recent_events": [event["message"] for event in self._events[-12:]],
        }

    def _construction_costs(self) -> dict[str, Any]:
        return {
            "rail_per_tile": economy.RAIL_COST_PER_TILE,
            "road_per_tile": economy.ROAD_COST_PER_TILE,
            "bridge_per_tile": economy.BRIDGE_COST_PER_TILE,
            "tunnel_per_tile": economy.TUNNEL_COST_PER_TILE,
            "signal": economy.SIGNAL_COST,
            "terraform_per_tile": economy.TERRAFORM_COST_PER_TILE,
            "demolish_per_tile": economy.DEMOLISH_COST_PER_TILE,
            "station": dict(economy.STATION_BASE_COST),
            "rail_station_per_platform_tile": economy.RAIL_STATION_COST_PER_TILE,
            "depot": dict(economy.DEPOT_COST),
            "airport_size_multiplier": {
                name: spec["cost"] for name, spec in economy.AIRPORT_SIZES.items()
            },
            "terrain_multiplier": {"FLAT": 1.0, "ROUGH": 1.4, "HILLY": 2.1, "MOUNTAIN": 3.6},
            "loan_interest_rate_annual": economy.LOAN_INTEREST_RATE,
        }

    def _vehicle_view(self, vehicle: dict[str, Any]) -> dict[str, Any]:
        engine = ENGINES_BY_ID[vehicle["engine_id"]]
        return {
            "vehicle_id": vehicle["vehicle_id"],
            "name": vehicle["name"],
            "kind": vehicle["kind"],
            "engine_id": vehicle["engine_id"],
            "engine_name": engine.name,
            "capacity": engine.capacity,
            "speed": engine.speed,
            "cargo_carried": self._cargo_totals(vehicle["cargo"]),
            "orders": [dict(order) for order in vehicle["orders"]],
            "current_order": vehicle["order_index"],
            "progress_tiles": round(vehicle["progress"], 2),
            "leg_distance_tiles": vehicle["leg_distance"],
            "running": vehicle["running"],
            "in_depot": vehicle["in_depot"],
            "age_years": round(self._age_years(vehicle), 2),
            "reliability": round(vehicle["reliability"], 3),
            "profit_this_year": vehicle["profit_this_year"],
            "profit_last_year": vehicle["profit_last_year"],
            "running_cost_annual": engine.running_cost,
            "idle_turns": vehicle["idle_turns"],
            "route_valid": vehicle["route_valid"],
            "route_problem": vehicle["route_problem"],
        }

    def _station_view(self, station: dict[str, Any]) -> dict[str, Any]:
        return {
            "station_id": station["station_id"],
            "name": station["name"],
            "kind": station["kind"],
            "tile": [station["x"], station["y"]],
            "platforms": station["platforms"],
            "length": station["length"],
            "catchment_radius": self._station_radius(station),
            "cargo_waiting": {
                cargo: sum(parcel["amt"] for parcel in parcels)
                for cargo, parcels in sorted(station["waiting"].items())
                if parcels
            },
            "capacity_per_cargo": self._station_capacity(station),
            "accepts": sorted(self._station_accepts(station)),
            "supplies": sorted(self._station_supplies(station)),
            "rating": round(station["rating"], 3),
            "turns_since_service": self._turn - station["last_service_turn"],
            "cargo_delivered_total": sum(station["cargo_delivered"].values()),
            "connected_to": sorted(self._connected_station_ids(station)),
        }

    def _industry_view(self, industry: Industry) -> dict[str, Any]:
        return {
            "industry_id": industry.industry_id,
            "name": industry.name,
            "type": industry.type,
            "tile": [industry.x, industry.y],
            "produces": {
                cargo: int(rate * industry.output_factor) for cargo, rate in sorted(industry.production.items())
            },
            "accepts": list(industry.accepts),
            "open": industry.open,
            "served_by": sorted(self._stations_covering(industry.x, industry.y)),
        }

    def _town_view(self, town: Town) -> dict[str, Any]:
        return {
            "town_id": town.town_id,
            "name": town.name,
            "tile": [town.x, town.y],
            "population": town.population,
            "produces": {
                "PASS": self._town_production(town, "PASS"),
                "MAIL": self._town_production(town, "MAIL"),
            },
            "served_by": sorted(self._stations_covering(town.x, town.y)),
        }

    # ==================================================================
    # Action execution
    # ==================================================================

    def apply(self, action: dict[str, Any]) -> ActionOutcome:
        handler = getattr(self, f"_do_{_snake(action['action'])}", None)
        if handler is None:  # pragma: no cover - guarded by schema validation
            return ActionOutcome.rejected(f"action {action['action']!r} is not implemented by the sim environment")
        return handler(action)

    # -- infrastructure ---------------------------------------------------

    def _do_build_rail(self, action: dict[str, Any]) -> ActionOutcome:
        return self._build_track(action, mode="RAIL")

    def _do_build_road(self, action: dict[str, Any]) -> ActionOutcome:
        return self._build_track(action, mode="ROAD")

    def _build_track(self, action: dict[str, Any], *, mode: str) -> ActionOutcome:
        start, end = tuple(action["from"]), tuple(action["to"])
        line = self._straight_line(start, end)
        if line is None:
            return ActionOutcome.rejected(
                f"{start} and {end} are not on a shared row, column or 45-degree diagonal; "
                "lay track in straight segments"
            )
        for x, y in line:
            if not self._map.in_bounds(x, y):
                return ActionOutcome.rejected(f"tile ({x}, {y}) is outside the map")
            if not self._map.is_land(x, y):
                return ActionOutcome.rejected(
                    f"tile ({x}, {y}) is water; use BuildBridge to cross it"
                )

        existing = self._rail if mode == "RAIL" else self._road
        new_tiles = [tile for tile in line if self._key(*tile) not in existing]
        if not new_tiles:
            return ActionOutcome.rejected("every tile on that line already carries this kind of track")

        multiplier_sum = sum(self._map.cost_multiplier(x, y) for x, y in new_tiles)
        cost = (
            economy.rail_cost(len(new_tiles), multiplier_sum)
            if mode == "RAIL"
            else economy.road_cost(len(new_tiles), multiplier_sum)
        )
        if not self._can_afford(cost):
            return self._insufficient_funds(cost)

        for x, y in new_tiles:
            existing.add(self._key(x, y))
        self._spend(cost, infrastructure=True)
        self._invalidate_network()
        return ActionOutcome.accepted(cost=cost, tiles_built=len(new_tiles))

    def _do_build_station(self, action: dict[str, Any]) -> ActionOutcome:
        x, y = action["tile"]
        kind = action["kind"]
        platforms = int(action.get("platforms", 1))
        length = int(action.get("length", 3)) if kind == "RAIL" else 1

        if not self._map.in_bounds(x, y):
            return ActionOutcome.rejected(f"tile ({x}, {y}) is outside the map")
        if kind == "DOCK":
            if not self._map.is_coastal(x, y):
                return ActionOutcome.rejected(f"tile ({x}, {y}) is not a coastal land tile; docks need one")
        elif not self._map.is_land(x, y):
            return ActionOutcome.rejected(f"tile ({x}, {y}) is water")

        occupied = self._station_at(x, y)
        if occupied is not None:
            return ActionOutcome.rejected(
                f"station {occupied['station_id']} ({occupied['name']}) already occupies tile ({x}, {y})"
            )
        if self._depot_at(x, y) is not None:
            return ActionOutcome.rejected(f"a depot already occupies tile ({x}, {y})")

        size = None
        cost = int(economy.station_cost(kind, platforms=platforms, length=length, size=size)
                   * self._map.cost_multiplier(x, y))
        if not self._can_afford(cost):
            return self._insufficient_funds(cost)

        station_id = self._next_id("station")
        name = action.get("name") or self._default_station_name(x, y, kind)
        self._stations[station_id] = {
            "station_id": station_id,
            "name": name,
            "kind": kind,
            "x": x,
            "y": y,
            "platforms": platforms,
            "length": length,
            "size": size,
            "waiting": {},
            "rating": 0.5,
            "last_service_turn": self._turn,
            "best_speed": 0,
            "best_reliability": 0.0,
            "cargo_delivered": {},
            "vehicles_served": 0,
            "build_turn": self._turn,
            "renames": 0,
        }
        # Stations are part of their mode's network, so land routes can be traced
        # straight from station tile to station tile.
        self._attach_station_to_network(self._stations[station_id])
        self._spend(cost, infrastructure=True)
        self._invalidate_network()
        return ActionOutcome.accepted(cost=cost, station_id=station_id)

    def _do_build_airport(self, action: dict[str, Any]) -> ActionOutcome:
        x, y = action["tile"]
        size = action.get("size", "SMALL")
        if not self._map.in_bounds(x, y):
            return ActionOutcome.rejected(f"tile ({x}, {y}) is outside the map")
        if not self._map.is_land(x, y):
            return ActionOutcome.rejected(f"tile ({x}, {y}) is water")
        if self._station_at(x, y) is not None:
            return ActionOutcome.rejected(f"a station already occupies tile ({x}, {y})")

        cost = int(economy.station_cost("AIRPORT", size=size) * self._map.cost_multiplier(x, y))
        if not self._can_afford(cost):
            return self._insufficient_funds(cost)

        station_id = self._next_id("station")
        self._stations[station_id] = {
            "station_id": station_id,
            "name": action.get("name") or self._default_station_name(x, y, "AIRPORT"),
            "kind": "AIRPORT",
            "x": x,
            "y": y,
            "platforms": 1,
            "length": 1,
            "size": size,
            "waiting": {},
            "rating": 0.5,
            "last_service_turn": self._turn,
            "best_speed": 0,
            "best_reliability": 0.0,
            "cargo_delivered": {},
            "vehicles_served": 0,
            "build_turn": self._turn,
            "renames": 0,
        }
        self._spend(cost, infrastructure=True)
        self._invalidate_network()
        return ActionOutcome.accepted(cost=cost, station_id=station_id)

    def _do_build_dock(self, action: dict[str, Any]) -> ActionOutcome:
        return self._do_build_station({"action": "BuildStation", "tile": action["tile"], "kind": "DOCK",
                                       **({"name": action["name"]} if "name" in action else {})})

    def _do_build_depot(self, action: dict[str, Any]) -> ActionOutcome:
        x, y = action["tile"]
        kind = action["kind"]
        if not self._map.in_bounds(x, y):
            return ActionOutcome.rejected(f"tile ({x}, {y}) is outside the map")

        mode = VEHICLE_MODE[kind]
        if mode == "WATER":
            if not self._map.is_coastal(x, y):
                return ActionOutcome.rejected(f"tile ({x}, {y}) is not coastal; ship depots need a coast")
        elif not self._map.is_land(x, y):
            return ActionOutcome.rejected(f"tile ({x}, {y}) is water")

        if self._station_at(x, y) is not None or self._depot_at(x, y) is not None:
            return ActionOutcome.rejected(f"tile ({x}, {y}) is already occupied")

        cost = int(economy.DEPOT_COST[kind] * self._map.cost_multiplier(x, y))
        if not self._can_afford(cost):
            return self._insufficient_funds(cost)

        depot_id = self._next_id("depot")
        self._depots[depot_id] = {"depot_id": depot_id, "kind": kind, "x": x, "y": y, "build_turn": self._turn}
        if mode == "RAIL":
            self._rail.add(self._key(x, y))
        elif mode == "ROAD":
            self._road.add(self._key(x, y))
        self._spend(cost, infrastructure=True)
        self._invalidate_network()
        return ActionOutcome.accepted(cost=cost, depot_id=depot_id)

    def _do_build_bridge(self, action: dict[str, Any]) -> ActionOutcome:
        start, end = tuple(action["from"]), tuple(action["to"])
        mode = action["mode"]
        line = self._straight_line(start, end)
        if line is None:
            return ActionOutcome.rejected(f"{start} and {end} must share a row or column for a bridge")
        if len(line) < 3:
            return ActionOutcome.rejected("a bridge needs at least one tile to span; endpoints must be 2+ tiles apart")
        for endpoint in (start, end):
            if not self._map.is_land(*endpoint):
                return ActionOutcome.rejected(f"bridge endpoint {endpoint} must be on land")
        span = line[1:-1]
        if all(self._map.is_land(x, y) for x, y in span):
            return ActionOutcome.rejected(
                "nothing to bridge: the span is all land, so lay track directly instead"
            )

        cost = economy.BRIDGE_COST_PER_TILE * len(span)
        if not self._can_afford(cost):
            return self._insufficient_funds(cost)

        network = self._rail if mode == "RAIL" else self._road
        for x, y in line:
            network.add(self._key(x, y))
        self._bridges.append({"from": list(start), "to": list(end), "mode": mode, "tiles": len(span)})
        self._spend(cost, infrastructure=True)
        self._invalidate_network()
        return ActionOutcome.accepted(cost=cost, span_tiles=len(span))

    def _do_build_tunnel(self, action: dict[str, Any]) -> ActionOutcome:
        start, end = tuple(action["from"]), tuple(action["to"])
        mode = action["mode"]
        line = self._straight_line(start, end)
        if line is None:
            return ActionOutcome.rejected(f"{start} and {end} must share a row or column for a tunnel")
        if len(line) < 3:
            return ActionOutcome.rejected("a tunnel needs at least one tile to pass under")
        span = line[1:-1]
        if not any(self._map.terrain_at(x, y) in ("HILLY", "MOUNTAIN") for x, y in span):
            return ActionOutcome.rejected(
                "tunnels must pass under hilly or mountainous terrain; this span has none"
            )

        cost = economy.TUNNEL_COST_PER_TILE * len(span)
        if not self._can_afford(cost):
            return self._insufficient_funds(cost)

        network = self._rail if mode == "RAIL" else self._road
        for x, y in line:
            network.add(self._key(x, y))
        self._tunnels.append({"from": list(start), "to": list(end), "mode": mode, "tiles": len(span)})
        self._spend(cost, infrastructure=True)
        self._invalidate_network()
        return ActionOutcome.accepted(cost=cost, span_tiles=len(span))

    def _do_build_signal(self, action: dict[str, Any]) -> ActionOutcome:
        x, y = action["tile"]
        key = self._key(x, y)
        if key not in self._rail:
            return ActionOutcome.rejected(f"tile ({x}, {y}) has no rail track to signal")
        if key in self._signals:
            return ActionOutcome.rejected(f"tile ({x}, {y}) already has a signal")
        cost = economy.SIGNAL_COST
        if not self._can_afford(cost):
            return self._insufficient_funds(cost)
        self._signals[key] = action.get("type", "BLOCK")
        self._spend(cost, infrastructure=True)
        return ActionOutcome.accepted(cost=cost)

    def _do_terraform(self, action: dict[str, Any]) -> ActionOutcome:
        tiles = self._rectangle(action["from"], action["to"])
        if tiles is None:
            return ActionOutcome.rejected("terraform area is outside the map")
        if len(tiles) > 256:
            return ActionOutcome.rejected(f"terraform area of {len(tiles)} tiles exceeds the 256-tile limit")

        direction = action["direction"]
        cost = economy.TERRAFORM_COST_PER_TILE * len(tiles)
        if not self._can_afford(cost):
            return self._insufficient_funds(cost)

        order = ["WATER", "FLAT", "ROUGH", "HILLY", "MOUNTAIN"]
        changed = 0
        for x, y in tiles:
            current = self._map.terrain_at(x, y)
            if current == "WATER":
                continue  # Reclaiming land from sea is out of scope.
            index = order.index(current)
            if direction == "RAISE":
                target = order[min(len(order) - 1, index + 1)]
            elif direction == "LOWER":
                target = order[max(1, index - 1)]
            else:
                target = "FLAT"
            if target != current:
                self._map.set_terrain(x, y, target)
                changed += 1

        self._spend(cost, infrastructure=True)
        return ActionOutcome.accepted(cost=cost, tiles_changed=changed)

    def _do_demolish(self, action: dict[str, Any]) -> ActionOutcome:
        tiles = self._rectangle(action["from"], action["to"])
        if tiles is None:
            return ActionOutcome.rejected("demolish area is outside the map")
        if len(tiles) > 256:
            return ActionOutcome.rejected(f"demolish area of {len(tiles)} tiles exceeds the 256-tile limit")

        cost = economy.DEMOLISH_COST_PER_TILE * len(tiles)
        if not self._can_afford(cost):
            return self._insufficient_funds(cost)

        removed_track = 0
        removed_stations: list[int] = []
        removed_depots: list[int] = []
        for x, y in tiles:
            key = self._key(x, y)
            removed_track += int(key in self._rail) + int(key in self._road)
            self._rail.discard(key)
            self._road.discard(key)
            self._signals.pop(key, None)
            station = self._station_at(x, y)
            if station is not None:
                removed_stations.append(station["station_id"])
                del self._stations[station["station_id"]]
            depot = self._depot_at(x, y)
            if depot is not None:
                removed_depots.append(depot["depot_id"])
                del self._depots[depot["depot_id"]]

        # Vehicles whose orders referenced a demolished station keep running but
        # are flagged invalid, which is exactly the self-inflicted damage the
        # decision-quality metrics are meant to catch.
        for station_id in removed_stations:
            for vehicle in self._vehicles.values():
                if any(order["station_id"] == station_id for order in vehicle["orders"]):
                    vehicle["orders"] = [o for o in vehicle["orders"] if o["station_id"] != station_id]
                    vehicle["order_index"] = 0
                    vehicle["progress"] = 0.0

        self._spend(cost)
        self._invalidate_network()
        return ActionOutcome.accepted(
            cost=cost,
            track_tiles_removed=removed_track,
            stations_removed=removed_stations,
            depots_removed=removed_depots,
        )

    # -- fleet ------------------------------------------------------------

    def _do_purchase_vehicle(self, action: dict[str, Any]) -> ActionOutcome:
        depot = self._depots.get(action["depot_id"])
        if depot is None:
            return ActionOutcome.rejected(f"no depot with id {action['depot_id']}")
        engine = ENGINES_BY_ID.get(action["engine_id"])
        if engine is None:
            return ActionOutcome.rejected(
                f"unknown engine {action['engine_id']!r}; see available_engines in the state"
            )
        if not engine.available_in(self.year):
            return ActionOutcome.rejected(
                f"engine {engine.engine_id!r} is not available in {self.year} "
                f"(introduced {engine.intro_year}, retired {engine.retire_year})"
            )
        if engine.kind != depot["kind"]:
            return ActionOutcome.rejected(
                f"engine {engine.engine_id!r} is a {engine.kind} but depot {depot['depot_id']} is a {depot['kind']} depot"
            )

        count = int(action.get("count", 1))
        cost = engine.cost * count
        if not self._can_afford(cost):
            return self._insufficient_funds(cost)

        orders = _normalise_orders(action.get("orders", []))
        for order in orders:
            station = self._stations.get(order["station_id"])
            if station is None:
                return ActionOutcome.rejected(f"order references unknown station {order['station_id']}")
            if station["kind"] not in VEHICLE_STATION_KINDS[engine.kind]:
                allowed = ", ".join(VEHICLE_STATION_KINDS[engine.kind])
                return ActionOutcome.rejected(
                    f"a {engine.kind} cannot call at station {station['station_id']} "
                    f"(kind {station['kind']}); it needs {allowed}"
                )

        created: list[int] = []
        for index in range(count):
            vehicle_id = self._next_id("vehicle")
            name = action.get("name") or f"{engine.name} {vehicle_id}"
            if count > 1:
                name = f"{name} #{index + 1}"
            self._vehicles[vehicle_id] = {
                "vehicle_id": vehicle_id,
                "name": name,
                "kind": engine.kind,
                "engine_id": engine.engine_id,
                "orders": [dict(order) for order in orders],
                "order_index": 0,
                "progress": 0.0,
                "leg_distance": 0,
                "cargo": [],
                "bought_day": self._day,
                "purchase_cost": engine.cost,
                "running": bool(orders),
                "in_depot": not orders,
                "home_depot_id": depot["depot_id"],
                "reliability": engine.reliability,
                "profit_this_year": 0,
                "profit_last_year": 0,
                "revenue_total": 0,
                "cost_total": 0,
                "distance_run": 0,
                "breakdowns": 0,
                "last_service_day": self._day,
                "idle_turns": 0,
                "servicing": False,
                "route_valid": True,
                "route_problem": "",
                "deliveries": 0,
                "units_delivered": 0,
            }
            created.append(vehicle_id)

        self._company["engine_generations_bought"].extend([engine_generation(engine)] * count)
        self._company["kinds_bought"].extend([engine.kind] * count)
        self._spend(cost)
        self._revalidate_routes()
        return ActionOutcome.accepted(cost=cost, vehicle_ids=created)

    def _do_sell_vehicle(self, action: dict[str, Any]) -> ActionOutcome:
        vehicle = self._vehicles.get(action["vehicle_id"])
        if vehicle is None:
            return ActionOutcome.rejected(f"no vehicle with id {action['vehicle_id']}")
        value = economy.vehicle_resale_value(vehicle["purchase_cost"], self._age_years(vehicle))
        del self._vehicles[action["vehicle_id"]]
        self._company["cash"] += value
        return ActionOutcome.accepted(cost=-value, refund=value)

    def _do_modify_orders(self, action: dict[str, Any]) -> ActionOutcome:
        vehicle = self._vehicles.get(action["vehicle_id"])
        if vehicle is None:
            return ActionOutcome.rejected(f"no vehicle with id {action['vehicle_id']}")
        orders = _normalise_orders(action["orders"])
        for order in orders:
            station = self._stations.get(order["station_id"])
            if station is None:
                return ActionOutcome.rejected(f"order references unknown station {order['station_id']}")
            if station["kind"] not in VEHICLE_STATION_KINDS[vehicle["kind"]]:
                return ActionOutcome.rejected(
                    f"a {vehicle['kind']} cannot call at station {station['station_id']} (kind {station['kind']})"
                )
        vehicle["orders"] = [dict(order) for order in orders]
        vehicle["order_index"] = 0
        vehicle["progress"] = 0.0
        vehicle["running"] = bool(orders)
        vehicle["in_depot"] = not orders
        self._revalidate_routes()
        return ActionOutcome.accepted(orders=len(orders))

    def _do_send_vehicle_to_depot(self, action: dict[str, Any]) -> ActionOutcome:
        vehicle = self._vehicles.get(action["vehicle_id"])
        if vehicle is None:
            return ActionOutcome.rejected(f"no vehicle with id {action['vehicle_id']}")
        vehicle["servicing"] = True
        return ActionOutcome.accepted()

    def _do_start_stop_vehicle(self, action: dict[str, Any]) -> ActionOutcome:
        vehicle = self._vehicles.get(action["vehicle_id"])
        if vehicle is None:
            return ActionOutcome.rejected(f"no vehicle with id {action['vehicle_id']}")
        if action["running"] and not vehicle["orders"]:
            return ActionOutcome.rejected(
                f"vehicle {vehicle['vehicle_id']} has no orders; give it a route with ModifyOrders first"
            )
        vehicle["running"] = bool(action["running"])
        return ActionOutcome.accepted()

    # -- admin & finance ---------------------------------------------------

    def _do_rename_station(self, action: dict[str, Any]) -> ActionOutcome:
        station = self._stations.get(action["station_id"])
        if station is None:
            return ActionOutcome.rejected(f"no station with id {action['station_id']}")
        station["name"] = action["name"]
        station["renames"] += 1
        return ActionOutcome.accepted()

    def _do_take_loan(self, action: dict[str, Any]) -> ActionOutcome:
        amount = int(action["amount"])
        headroom = self._company["max_loan"] - self._company["loan"]
        if headroom <= 0:
            return ActionOutcome.rejected(
                f"loan is already at its maximum of £{self._company['max_loan']:,}"
            )
        if amount > headroom:
            return ActionOutcome.rejected(
                f"can only borrow £{headroom:,} more (loan £{self._company['loan']:,} "
                f"of £{self._company['max_loan']:,})"
            )
        self._company["loan"] += amount
        self._company["cash"] += amount
        return ActionOutcome.accepted(cost=-amount, borrowed=amount)

    def _do_repay_loan(self, action: dict[str, Any]) -> ActionOutcome:
        amount = int(action["amount"])
        if amount > self._company["loan"]:
            return ActionOutcome.rejected(
                f"outstanding loan is only £{self._company['loan']:,}"
            )
        if amount > self._company["cash"]:
            return ActionOutcome.rejected(
                f"repaying £{amount:,} needs more than the £{self._company['cash']:,} in cash"
            )
        self._company["loan"] -= amount
        self._company["cash"] -= amount
        return ActionOutcome.accepted(cost=amount, repaid=amount)

    def _do_skip_turn(self, action: dict[str, Any]) -> ActionOutcome:
        return ActionOutcome.accepted()

    # ==================================================================
    # Turn advance
    # ==================================================================

    def advance(self) -> TurnReport:
        if self._done:
            return TurnReport(done=True, termination_reason=self._termination_reason)

        turn_rng = self._rng.split(f"turn:{self._turn}")
        events: list[dict[str, Any]] = []

        self._company["revenue_this_turn"] = 0
        self._company["costs_this_turn"] = 0

        self._day += self._days_per_turn
        self._turn += 1

        apply_scheduled_events(self, turn_rng.split("events"), events)
        self._produce_cargo(turn_rng.split("production"))
        self._run_vehicles(turn_rng.split("vehicles"), events)
        self._recompute_station_ratings()
        self._charge_costs()
        self._grow_towns(turn_rng.split("growth"))
        step_competitors(self, turn_rng.split("competitors"), events)
        self._roll_year_if_needed()

        self._events.extend(events)
        report = self._check_termination(events)
        return report

    def _produce_cargo(self, rng: DeterministicRNG) -> None:
        """Move this turn's industry and town output into station catchments."""
        months = self._days_per_turn / DAYS_PER_MONTH

        for industry in self._industries:
            if not industry.open:
                continue
            covering = self._stations_covering(industry.x, industry.y)
            if not covering:
                continue
            for cargo, rate in sorted(industry.production.items()):
                total = int(rate * industry.output_factor * months)
                if total <= 0:
                    continue
                self._deposit_cargo(covering, cargo, total, industry.x, industry.y, rng)

        for town in self._towns:
            covering = self._stations_covering(town.x, town.y)
            if not covering:
                continue
            for cargo in TOWN_CARGO:
                total = int(self._town_production(town, cargo) * months)
                if total <= 0:
                    continue
                self._deposit_cargo(covering, cargo, total, town.x, town.y, rng)

    def _deposit_cargo(
        self,
        station_ids: list[int],
        cargo: str,
        amount: int,
        origin_x: int,
        origin_y: int,
        rng: DeterministicRNG,
    ) -> None:
        """Split ``amount`` of cargo across the stations covering its source.

        Split weight is the station's rating, so a well-run station attracts more
        of a shared source than a neglected one -- and a competitor's station in
        the same catchment takes a share too.
        """
        candidates = [self._stations[sid] for sid in station_ids if sid in self._stations]
        if not candidates:
            return

        competitor_share = self._competitor_catchment_share(origin_x, origin_y)
        available = int(amount * (1.0 - competitor_share))
        if available <= 0:
            return

        weights = [max(0.05, station["rating"]) for station in candidates]
        total_weight = sum(weights)
        for station, weight in zip(candidates, weights):
            share = int(available * weight / total_weight)
            if share <= 0:
                continue
            capacity = self._station_capacity(station)
            parcels = station["waiting"].setdefault(cargo, [])
            current = sum(parcel["amt"] for parcel in parcels)
            room = max(0, capacity - current)
            accepted = min(share, room)
            if accepted <= 0:
                continue
            parcels.append({"c": cargo, "amt": accepted, "ox": origin_x, "oy": origin_y, "day": self._day})
            _merge_parcels(parcels)

    def _run_vehicles(self, rng: DeterministicRNG, events: list[dict[str, Any]]) -> None:
        """Move every vehicle, handling arrivals, loading, unloading and revenue."""
        breakdown_multiplier = float(self._params.get("breakdown_multiplier", 1.0))

        for vehicle in self._sorted(self._vehicles):
            vehicle["reliability"] = economy.vehicle_reliability(
                ENGINES_BY_ID[vehicle["engine_id"]].reliability,
                (self._day - vehicle["last_service_day"]) / DAYS_PER_YEAR,
            )

            if not vehicle["running"] or len(vehicle["orders"]) < 2 or not vehicle["route_valid"]:
                vehicle["idle_turns"] += 1
                continue

            # A breakdown costs the vehicle its turn and some repair money.
            breakdown_chance = (1.0 - vehicle["reliability"]) * 0.22 * breakdown_multiplier
            if rng.chance(breakdown_chance):
                vehicle["breakdowns"] += 1
                repair = int(ENGINES_BY_ID[vehicle["engine_id"]].running_cost * 0.18)
                self._spend(repair)
                vehicle["cost_total"] += repair
                vehicle["profit_this_year"] -= repair
                events.append(
                    {
                        "type": "vehicle_breakdown",
                        "vehicle_id": vehicle["vehicle_id"],
                        "message": f"{vehicle['name']} broke down and lost the month to repairs",
                    }
                )
                continue

            if vehicle["servicing"]:
                vehicle["last_service_day"] = self._day
                vehicle["servicing"] = False
                vehicle["reliability"] = ENGINES_BY_ID[vehicle["engine_id"]].reliability
                continue

            self._advance_vehicle(vehicle, rng, events)

    def _advance_vehicle(
        self, vehicle: dict[str, Any], rng: DeterministicRNG, events: list[dict[str, Any]]
    ) -> None:
        engine = ENGINES_BY_ID[vehicle["engine_id"]]
        budget = economy.tiles_per_turn(engine.speed, self._days_per_turn, vehicle["reliability"])
        vehicle["in_depot"] = False
        moved_any = False

        # A vehicle can complete several short legs in one turn; the cap stops a
        # pathological zero-length route from spinning forever.
        for _ in range(24):
            if budget <= 0:
                break
            leg = self._current_leg(vehicle)
            if leg is None:
                vehicle["idle_turns"] += 1
                return
            distance = leg
            vehicle["leg_distance"] = distance
            remaining = max(0.0, distance - vehicle["progress"])
            if remaining > budget:
                vehicle["progress"] += budget
                vehicle["distance_run"] += int(budget)
                budget = 0.0
                moved_any = True
                break
            budget -= remaining
            vehicle["progress"] = 0.0
            vehicle["distance_run"] += int(remaining)
            moved_any = True
            vehicle["order_index"] = (vehicle["order_index"] + 1) % len(vehicle["orders"])
            self._call_at_station(vehicle, events)

        vehicle["idle_turns"] = 0 if moved_any else vehicle["idle_turns"] + 1

    def _call_at_station(self, vehicle: dict[str, Any], events: list[dict[str, Any]]) -> None:
        """Unload, take revenue, then load, at the vehicle's current order."""
        order = vehicle["orders"][vehicle["order_index"]]
        station = self._stations.get(order["station_id"])
        if station is None:
            vehicle["route_valid"] = False
            vehicle["route_problem"] = f"station {order['station_id']} no longer exists"
            return

        engine = ENGINES_BY_ID[vehicle["engine_id"]]
        flags = set(order.get("flags") or ["LOAD_ANY"])
        station["last_service_turn"] = self._turn
        station["vehicles_served"] += 1
        station["best_speed"] = max(station["best_speed"], engine.speed)
        station["best_reliability"] = max(station["best_reliability"], vehicle["reliability"])

        accepted_here = self._station_accepts(station)

        if "NO_UNLOAD" not in flags:
            kept: list[dict[str, Any]] = []
            for parcel in vehicle["cargo"]:
                transfer = "TRANSFER" in flags
                deliverable = parcel["c"] in accepted_here or "UNLOAD_ALL" in flags
                if not deliverable and not transfer:
                    kept.append(parcel)
                    continue

                distance = _tile_distance(parcel["ox"], parcel["oy"], station["x"], station["y"])
                transit_days = max(0, self._day - parcel["day"])
                revenue = economy.cargo_payment(
                    parcel["c"], parcel["amt"], distance, transit_days, station["rating"]
                )
                if transfer and parcel["c"] not in accepted_here:
                    # A transfer credits the haul so far, then leaves the cargo
                    # waiting for the next leg with its origin preserved.
                    revenue = int(revenue * 0.62)
                    parcels = station["waiting"].setdefault(parcel["c"], [])
                    parcels.append(dict(parcel, day=self._day))
                    _merge_parcels(parcels)
                else:
                    station["cargo_delivered"][parcel["c"]] = (
                        station["cargo_delivered"].get(parcel["c"], 0) + parcel["amt"]
                    )
                    self._credit_delivery(station, parcel, distance)

                self._earn(revenue)
                vehicle["revenue_total"] += revenue
                vehicle["profit_this_year"] += revenue
                vehicle["deliveries"] += 1
                vehicle["units_delivered"] += parcel["amt"]
                self._company["delivery_distance_total"] += distance * parcel["amt"]
                self._company["deliveries"] += 1
                self._company["units_delivered"] += parcel["amt"]
                self._company["cargo_delivered"][parcel["c"]] = (
                    self._company["cargo_delivered"].get(parcel["c"], 0) + parcel["amt"]
                )
            vehicle["cargo"] = kept

        if "NO_LOAD" in flags or "UNLOAD_ALL" in flags:
            return

        space = engine.capacity - sum(parcel["amt"] for parcel in vehicle["cargo"])
        if space <= 0:
            return

        wanted = set(order.get("cargo") or engine.cargo)
        for cargo in sorted(station["waiting"]):
            if space <= 0:
                break
            if cargo not in wanted or cargo not in engine.cargo:
                continue
            parcels = station["waiting"][cargo]
            while parcels and space > 0:
                parcel = parcels[0]
                take = min(space, parcel["amt"])
                vehicle["cargo"].append(
                    {"c": cargo, "amt": take, "ox": parcel["ox"], "oy": parcel["oy"], "day": parcel["day"]}
                )
                parcel["amt"] -= take
                space -= take
                if parcel["amt"] <= 0:
                    parcels.pop(0)
            if not parcels:
                del station["waiting"][cargo]

    def _credit_delivery(self, station: dict[str, Any], parcel: dict[str, Any], distance: int) -> None:
        """Record a delivery against the town or industry that consumed it."""
        for town in self._towns:
            if _tile_distance(town.x, town.y, station["x"], station["y"]) <= self._station_radius(station):
                town.delivered[parcel["c"]] = town.delivered.get(parcel["c"], 0) + parcel["amt"]
                break
        for industry in self._industries:
            if not industry.open or parcel["c"] not in industry.accepts:
                continue
            if _tile_distance(industry.x, industry.y, station["x"], station["y"]) <= self._station_radius(station):
                # Supplying a secondary industry raises its own output, which is
                # what makes production chains worth building.
                industry.output_factor = min(2.5, industry.output_factor + parcel["amt"] * 0.0012)
                break

    def _charge_costs(self) -> None:
        """Running costs, infrastructure maintenance and loan interest."""
        year_fraction = self._days_per_turn / DAYS_PER_YEAR

        running = 0
        for vehicle in self._vehicles.values():
            engine = ENGINES_BY_ID[vehicle["engine_id"]]
            cost = int(engine.running_cost * year_fraction)
            running += cost
            vehicle["cost_total"] += cost
            vehicle["profit_this_year"] -= cost

        maintenance = int(
            (
                len(self._rail) * economy.RAIL_MAINTENANCE_PER_TILE_YEAR
                + len(self._road) * economy.ROAD_MAINTENANCE_PER_TILE_YEAR
                + sum(
                    economy.STATION_MAINTENANCE_PER_YEAR[station["kind"]]
                    for station in self._stations.values()
                )
            )
            * year_fraction
        )

        interest = economy.loan_interest(self._company["loan"], self._days_per_turn)
        self._company["interest_total"] += interest

        self._spend(running + maintenance + interest)
        self._accounting["running_last_turn"] = running
        self._accounting["maintenance_last_turn"] = maintenance
        self._accounting["interest_last_turn"] = interest

    def _grow_towns(self, rng: DeterministicRNG) -> None:
        """Grow towns that are being served; shrink nothing.

        Growth compounds, so early network investment pays off later -- the
        mechanism that rewards long-horizon planning over turn-by-turn greed.
        """
        for town in self._towns:
            covering = [self._stations[sid] for sid in self._stations_covering(town.x, town.y) if sid in self._stations]
            if not covering:
                continue
            best_rating = max(station["rating"] for station in covering)
            passengers_moved = sum(
                station["cargo_delivered"].get("PASS", 0) for station in covering
            )
            rate = 0.004 + 0.020 * best_rating + min(0.012, passengers_moved / 250_000)
            town.growth_credit += town.population * rate
            if town.growth_credit >= 1.0:
                gained = int(town.growth_credit)
                town.population += gained
                town.growth_credit -= gained

    def _roll_year_if_needed(self) -> None:
        """At each year boundary, roll per-year profit accumulators."""
        if self._day % DAYS_PER_YEAR != 0:
            return
        self._company["profit_last_year"] = (
            self._company["revenue_this_year"] - self._company["costs_this_year"]
        )
        self._company["revenue_this_year"] = 0
        self._company["costs_this_year"] = 0
        for vehicle in self._vehicles.values():
            vehicle["profit_last_year"] = vehicle["profit_this_year"]
            vehicle["profit_this_year"] = 0

    def _check_termination(self, events: list[dict[str, Any]]) -> TurnReport:
        messages = [event["message"] for event in events]

        if self._company["cash"] < -OVERDRAFT_LIMIT and self.company_value() <= 0:
            self._done = True
            self._termination_reason = "bankrupt"
            messages.append("The company is bankrupt: cash exhausted and no assets left to sell.")
        elif self._turn >= self._total_turns():
            self._done = True
            self._termination_reason = "turn_limit"

        return TurnReport(
            events=messages,
            event_records=list(events),
            done=self._done,
            termination_reason=self._termination_reason,
        )

    def _total_turns(self) -> int:
        return int(self._params.get("turns", 60))

    # ==================================================================
    # Derived quantities
    # ==================================================================

    def company_value(self) -> int:
        """Cash, minus debt, plus what the fleet and network are worth."""
        fleet = sum(
            economy.vehicle_resale_value(vehicle["purchase_cost"], self._age_years(vehicle))
            for vehicle in self._vehicles.values()
        )
        return (
            self._company["cash"]
            - self._company["loan"]
            + fleet
            + economy.infrastructure_value(self._company["infrastructure_spend"])
        )

    def financial_snapshot(self) -> dict[str, Any]:
        """Per-turn financial figures, consumed by the metric functions."""
        return {
            "cash": self._company["cash"],
            "loan": self._company["loan"],
            "company_value": self.company_value(),
            "net_worth": self._company["cash"] - self._company["loan"],
            "revenue": self._company["revenue_this_turn"],
            "costs": self._company["costs_this_turn"],
            "profit": self._company["revenue_this_turn"] - self._company["costs_this_turn"],
            "revenue_total": self._company["revenue_total"],
            "costs_total": self._company["costs_total"],
            "interest_total": self._company["interest_total"],
            "interest_this_turn": self._accounting.get("interest_last_turn", 0),
            "maintenance_this_turn": self._accounting.get("maintenance_last_turn", 0),
            "running_cost_this_turn": self._accounting.get("running_last_turn", 0),
            "infrastructure_spend": self._company["infrastructure_spend"],
        }

    def logistics_snapshot(self) -> dict[str, Any]:
        """Per-turn logistics figures, consumed by the metric functions."""
        delivered = dict(self._company["cargo_delivered"])
        vehicles = list(self._vehicles.values())
        idle = [vehicle for vehicle in vehicles if vehicle["idle_turns"] > 0]
        waiting_total = sum(
            parcel["amt"]
            for station in self._stations.values()
            for parcels in station["waiting"].values()
            for parcel in parcels
        )
        capacity_total = sum(
            self._station_capacity(station) * max(1, len(station["waiting"]))
            for station in self._stations.values()
        )
        return {
            "cargo_delivered": delivered,
            "units_delivered": self._company["units_delivered"],
            "passengers_delivered": delivered.get("PASS", 0),
            "deliveries": self._company["deliveries"],
            "delivery_distance_total": self._company["delivery_distance_total"],
            "vehicles": len(vehicles),
            "idle_vehicles": len(idle),
            "vehicles_with_valid_route": sum(1 for vehicle in vehicles if vehicle["route_valid"]),
            "cargo_waiting": waiting_total,
            "station_capacity": capacity_total,
            "station_ratings": {
                str(station["station_id"]): round(station["rating"], 4)
                for station in self._stations.values()
            },
            "connected_components": self._count_components(),
            "dead_end_stations": self._count_dead_end_stations(),
            "towns_served": sum(1 for town in self._towns if self._stations_covering(town.x, town.y)),
            "industries_connected": sum(
                1 for industry in self._industries if industry.open and self._stations_covering(industry.x, industry.y)
            ),
            "transfer_orders": sum(
                1
                for vehicle in vehicles
                for order in vehicle["orders"]
                if "TRANSFER" in (order.get("flags") or [])
            ),
        }

    def infrastructure_snapshot(self) -> dict[str, Any]:
        """Per-turn infrastructure figures, consumed by the metric functions."""
        by_kind: dict[str, int] = {}
        for station in self._stations.values():
            by_kind[station["kind"]] = by_kind.get(station["kind"], 0) + 1
        return {
            "rail_tiles": len(self._rail),
            "road_tiles": len(self._road),
            "stations": len(self._stations),
            "stations_by_kind": by_kind,
            "depots": len(self._depots),
            "signals": len(self._signals),
            "bridges": len(self._bridges),
            "bridge_tiles": sum(bridge["tiles"] for bridge in self._bridges),
            "tunnels": len(self._tunnels),
            "tunnel_tiles": sum(tunnel["tiles"] for tunnel in self._tunnels),
            "airports": by_kind.get("AIRPORT", 0),
            "docks": by_kind.get("DOCK", 0),
            "infrastructure_cost": self._company["infrastructure_spend"],
            "vehicle_kinds_used": sorted({vehicle["kind"] for vehicle in self._vehicles.values()}),
            "engine_ids_used": sorted({vehicle["engine_id"] for vehicle in self._vehicles.values()}),
            "station_names": [station["name"] for station in self._sorted(self._stations)],
            "technology_gap": self._technology_gap(),
        }

    def _technology_gap(self) -> float:
        """Mean generations behind the newest available engine, across the fleet.

        Zero means every vehicle is state of the art; larger means the agent is
        still running obsolete stock it could have replaced.
        """
        if not self._vehicles:
            return 0.0
        year = self.year
        gaps = []
        for vehicle in self._vehicles.values():
            engine = ENGINES_BY_ID[vehicle["engine_id"]]
            gaps.append(max(0, latest_generation(engine.kind, year) - engine_generation(engine)))
        return sum(gaps) / len(gaps)

    # ==================================================================
    # Geometry, network and catchment helpers
    # ==================================================================

    def _key(self, x: int, y: int) -> int:
        return y * self._map.width + x

    def _unkey(self, key: int) -> tuple[int, int]:
        return key % self._map.width, key // self._map.width

    def _straight_line(self, start: Iterable[int], end: Iterable[int]) -> list[tuple[int, int]] | None:
        """Tiles on the straight line from ``start`` to ``end``, or ``None`` if
        the two are not aligned on a row, column or 45-degree diagonal."""
        x0, y0 = tuple(start)
        x1, y1 = tuple(end)
        dx, dy = x1 - x0, y1 - y0
        if dx == 0 and dy == 0:
            return [(x0, y0)]
        if dx != 0 and dy != 0 and abs(dx) != abs(dy):
            return None
        steps = max(abs(dx), abs(dy))
        step_x = (dx > 0) - (dx < 0)
        step_y = (dy > 0) - (dy < 0)
        return [(x0 + step_x * index, y0 + step_y * index) for index in range(steps + 1)]

    def _rectangle(self, start: Iterable[int], end: Iterable[int]) -> list[tuple[int, int]] | None:
        x0, y0 = tuple(start)
        x1, y1 = tuple(end)
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        lo_y, hi_y = min(y0, y1), max(y0, y1)
        if not (self._map.in_bounds(lo_x, lo_y) and self._map.in_bounds(hi_x, hi_y)):
            return None
        return [(x, y) for y in range(lo_y, hi_y + 1) for x in range(lo_x, hi_x + 1)]

    def _attach_station_to_network(self, station: dict[str, Any]) -> None:
        mode = STATION_MODE[station["kind"]]
        if mode == "RAIL":
            self._rail.add(self._key(station["x"], station["y"]))
        elif mode == "ROAD":
            self._road.add(self._key(station["x"], station["y"]))

    def _invalidate_network(self) -> None:
        self._network_revision += 1
        self._revalidate_routes()

    def _network_tiles(self, mode: str) -> set[int]:
        return self._rail if mode == "RAIL" else self._road

    def _route_distance(self, mode: str, a: dict[str, Any], b: dict[str, Any]) -> int | None:
        """Shortest network distance in tiles between two stations.

        Air and water routes need no built infrastructure, so they use straight
        line distance. Rail and road routes are traced over actual track with a
        BFS, which is what makes an unconnected route genuinely unprofitable
        rather than merely slower.
        """
        if mode in ("AIR", "WATER"):
            return _tile_distance(a["x"], a["y"], b["x"], b["y"])

        if self._distance_cache_revision != self._network_revision:
            self._distance_cache = {}
            self._distance_cache_revision = self._network_revision

        cache_key = (mode, a["station_id"], b["station_id"])
        if cache_key in self._distance_cache:
            return self._distance_cache[cache_key]

        tiles = self._network_tiles(mode)
        start = self._key(a["x"], a["y"])
        goal = self._key(b["x"], b["y"])
        result = None
        if start in tiles and goal in tiles:
            result = self._bfs_distance(tiles, start, goal)

        self._distance_cache[cache_key] = result
        self._distance_cache[(mode, b["station_id"], a["station_id"])] = result
        return result

    def _bfs_distance(self, tiles: set[int], start: int, goal: int) -> int | None:
        if start == goal:
            return 0
        width = self._map.width
        seen = {start}
        queue = deque([(start, 0)])
        while queue:
            key, distance = queue.popleft()
            x, y = key % width, key // width
            for nx, ny in neighbours(x, y):
                if not self._map.in_bounds(nx, ny):
                    continue
                neighbour_key = ny * width + nx
                if neighbour_key in seen or neighbour_key not in tiles:
                    continue
                if neighbour_key == goal:
                    return distance + 1
                seen.add(neighbour_key)
                queue.append((neighbour_key, distance + 1))
        return None

    def _current_leg(self, vehicle: dict[str, Any]) -> int | None:
        """Distance of the leg the vehicle is currently traversing."""
        orders = vehicle["orders"]
        if len(orders) < 2:
            return None
        current = self._stations.get(orders[vehicle["order_index"]]["station_id"])
        next_index = (vehicle["order_index"] + 1) % len(orders)
        following = self._stations.get(orders[next_index]["station_id"])
        if current is None or following is None:
            return None
        mode = VEHICLE_MODE[vehicle["kind"]]
        distance = self._route_distance(mode, current, following)
        if distance is None:
            return None
        return max(1, distance)

    def _revalidate_routes(self) -> None:
        """Recompute whether each vehicle's route is actually traversable."""
        for vehicle in self._vehicles.values():
            orders = vehicle["orders"]
            if len(orders) < 2:
                vehicle["route_valid"] = False
                vehicle["route_problem"] = "needs at least two stops to earn revenue"
                continue
            mode = VEHICLE_MODE[vehicle["kind"]]
            problem = ""
            for index in range(len(orders)):
                first = self._stations.get(orders[index]["station_id"])
                second = self._stations.get(orders[(index + 1) % len(orders)]["station_id"])
                if first is None or second is None:
                    problem = "an order refers to a station that no longer exists"
                    break
                if first["station_id"] == second["station_id"]:
                    continue
                if self._route_distance(mode, first, second) is None:
                    problem = (
                        f"no {mode.lower()} route connects {first['name']} to {second['name']}; "
                        "build track between them"
                    )
                    break
            vehicle["route_valid"] = not problem
            vehicle["route_problem"] = problem

    def _connected_station_ids(self, station: dict[str, Any]) -> list[int]:
        mode = STATION_MODE[station["kind"]]
        result = []
        for other in self._stations.values():
            if other["station_id"] == station["station_id"]:
                continue
            if STATION_MODE[other["kind"]] != mode:
                continue
            if self._route_distance(mode, station, other) is not None:
                result.append(other["station_id"])
        return result

    def _count_components(self) -> int:
        """Number of disjoint pieces the rail and road networks break into."""
        total = 0
        for tiles in (self._rail, self._road):
            seen: set[int] = set()
            for key in sorted(tiles):
                if key in seen:
                    continue
                total += 1
                stack = [key]
                seen.add(key)
                while stack:
                    current = stack.pop()
                    x, y = self._unkey(current)
                    for nx, ny in neighbours(x, y):
                        if not self._map.in_bounds(nx, ny):
                            continue
                        neighbour_key = self._key(nx, ny)
                        if neighbour_key in tiles and neighbour_key not in seen:
                            seen.add(neighbour_key)
                            stack.append(neighbour_key)
        return total

    def _count_dead_end_stations(self) -> int:
        """Stations no vehicle in the fleet ever calls at."""
        served = {
            order["station_id"]
            for vehicle in self._vehicles.values()
            for order in vehicle["orders"]
        }
        return sum(1 for station_id in self._stations if station_id not in served)

    def _station_radius(self, station: dict[str, Any]) -> int:
        return economy.catchment_radius(
            station["kind"],
            platforms=station["platforms"],
            length=station["length"],
            size=station.get("size"),
        )

    def _station_capacity(self, station: dict[str, Any]) -> int:
        return economy.station_capacity(
            station["kind"],
            platforms=station["platforms"],
            length=station["length"],
            size=station.get("size"),
        )

    def _stations_covering(self, x: int, y: int) -> list[int]:
        return sorted(
            station["station_id"]
            for station in self._stations.values()
            if _tile_distance(station["x"], station["y"], x, y) <= self._station_radius(station)
        )

    def _station_accepts(self, station: dict[str, Any]) -> set[str]:
        """Cargo this station can deliver into: what nearby consumers want."""
        radius = self._station_radius(station)
        accepted: set[str] = set()
        for town in self._towns:
            if _tile_distance(town.x, town.y, station["x"], station["y"]) <= radius:
                accepted.update(TOWN_CARGO)
                if town.population >= 1500:
                    accepted.add("GOOD")
                if town.population >= 2500:
                    accepted.add("VALU")
        for industry in self._industries:
            if not industry.open:
                continue
            if _tile_distance(industry.x, industry.y, station["x"], station["y"]) <= radius:
                accepted.update(industry.accepts)
        return accepted

    def _station_supplies(self, station: dict[str, Any]) -> set[str]:
        """Cargo this station's catchment produces."""
        radius = self._station_radius(station)
        supplied: set[str] = set()
        for town in self._towns:
            if _tile_distance(town.x, town.y, station["x"], station["y"]) <= radius:
                supplied.update(TOWN_CARGO)
        for industry in self._industries:
            if not industry.open:
                continue
            if _tile_distance(industry.x, industry.y, station["x"], station["y"]) <= radius:
                supplied.update(industry.production)
        return supplied

    def _station_at(self, x: int, y: int) -> dict[str, Any] | None:
        for station in self._stations.values():
            if station["x"] == x and station["y"] == y:
                return station
        return None

    def _depot_at(self, x: int, y: int) -> dict[str, Any] | None:
        for depot in self._depots.values():
            if depot["x"] == x and depot["y"] == y:
                return depot
        return None

    def _depot_connected(self, depot: dict[str, Any]) -> bool:
        mode = VEHICLE_MODE[depot["kind"]]
        if mode in ("AIR", "WATER"):
            return True
        tiles = self._network_tiles(mode)
        return any(
            self._key(nx, ny) in tiles
            for nx, ny in neighbours(depot["x"], depot["y"])
            if self._map.in_bounds(nx, ny)
        )

    def _default_station_name(self, x: int, y: int, kind: str) -> str:
        nearest = min(
            self._towns,
            key=lambda town: (_tile_distance(town.x, town.y, x, y), town.town_id),
            default=None,
        )
        suffix = {"RAIL": "Central", "BUS": "Bus Stop", "TRUCK": "Freight", "AIRPORT": "Airport", "DOCK": "Docks"}[kind]
        base = nearest.name if nearest else f"Site {x}-{y}"
        return f"{base} {suffix}"

    def _recompute_station_ratings(self) -> None:
        for station in self._stations.values():
            waiting = sum(
                parcel["amt"] for parcels in station["waiting"].values() for parcel in parcels
            )
            station["rating"] = economy.station_rating(
                waiting=waiting,
                capacity=self._station_capacity(station),
                turns_since_service=self._turn - station["last_service_turn"],
                best_vehicle_speed=station["best_speed"],
                vehicle_reliability=station["best_reliability"],
            )

    def _town_production(self, town: Town, cargo: str) -> int:
        """Monthly passenger or mail output for a town."""
        if cargo == "PASS":
            return max(1, int(town.population * 0.052))
        if cargo == "MAIL":
            return max(1, int(town.population * 0.018))
        return 0

    def _competitor_catchment_share(self, x: int, y: int) -> float:
        """How much of a source's output rivals take before we see it."""
        share = 0.0
        for rival in self._competitors:
            for claim in rival["claimed_industries"] + rival["claimed_towns"]:
                if _tile_distance(claim[0], claim[1], x, y) <= 5:
                    share += 0.18 * rival["skill"]
        return min(0.75, share)

    # ==================================================================
    # Money
    # ==================================================================

    def _can_afford(self, cost: int) -> bool:
        return self._company["cash"] >= cost

    def _insufficient_funds(self, cost: int) -> ActionOutcome:
        shortfall = cost - self._company["cash"]
        headroom = self._company["max_loan"] - self._company["loan"]
        hint = (
            f" TakeLoan can raise up to £{headroom:,} more."
            if headroom >= shortfall
            else " The loan facility cannot cover the shortfall either."
        )
        return ActionOutcome.rejected(
            f"costs £{cost:,} but only £{self._company['cash']:,} is available.{hint}",
            cost=cost,
            shortfall=shortfall,
        )

    def _spend(self, amount: int, *, infrastructure: bool = False) -> None:
        self._company["cash"] -= amount
        self._company["costs_total"] += amount
        self._company["costs_this_turn"] += amount
        self._company["costs_this_year"] += amount
        if infrastructure:
            self._company["infrastructure_spend"] += amount

    def _earn(self, amount: int) -> None:
        self._company["cash"] += amount
        self._company["revenue_total"] += amount
        self._company["revenue_this_turn"] += amount
        self._company["revenue_this_year"] += amount

    def _next_id(self, kind: str) -> int:
        value = self._counters[kind]
        self._counters[kind] = value + 1
        return value

    def _age_years(self, vehicle: dict[str, Any]) -> float:
        return (self._day - vehicle["bought_day"]) / DAYS_PER_YEAR

    @staticmethod
    def _cargo_totals(parcels: list[dict[str, Any]]) -> dict[str, int]:
        totals: dict[str, int] = {}
        for parcel in parcels:
            totals[parcel["c"]] = totals.get(parcel["c"], 0) + parcel["amt"]
        return totals

    @staticmethod
    def _sorted(mapping: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
        """Iterate a keyed collection in stable id order.

        Every loop that can affect results iterates in this order rather than
        dict order, so behaviour cannot depend on insertion history.
        """
        return [mapping[key] for key in sorted(mapping)]

    # ==================================================================
    # Snapshot / restore
    # ==================================================================

    def snapshot(self) -> dict[str, Any]:
        # Deep-copied on the way out: most of the values below are the live
        # dicts the simulator mutates every turn, so returning them directly
        # would hand the caller a checkpoint that quietly changes underneath it.
        return copy.deepcopy(self._snapshot_view())

    def _snapshot_view(self) -> dict[str, Any]:
        return {
            "sim_version": SIM_VERSION,
            "turn": self._turn,
            "day": self._day,
            "days_per_turn": self._days_per_turn,
            "start_year": self._start_year,
            "rng_state": self._rng.state,
            "params": self._params,
            "scenario_id": getattr(self._scenario, "scenario_id", ""),
            "map": self._map.to_dict(),
            "towns": [town.to_dict() for town in self._towns],
            "industries": [industry.to_dict() for industry in self._industries],
            "stations": [self._stations[key] for key in sorted(self._stations)],
            "depots": [self._depots[key] for key in sorted(self._depots)],
            "vehicles": [self._vehicles[key] for key in sorted(self._vehicles)],
            "rail": sorted(self._rail),
            "road": sorted(self._road),
            "signals": {str(key): value for key, value in sorted(self._signals.items())},
            "bridges": self._bridges,
            "tunnels": self._tunnels,
            "competitors": self._competitors,
            "company": self._company,
            "counters": self._counters,
            "events": self._events,
            "done": self._done,
            "termination_reason": self._termination_reason,
            "accounting": self._accounting,
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        data = copy.deepcopy(snapshot)
        if data.get("sim_version") != SIM_VERSION:
            raise ValueError(
                f"snapshot was produced by sim {data.get('sim_version')!r}, "
                f"but this build is {SIM_VERSION!r}; resuming would break determinism"
            )
        self._turn = data["turn"]
        self._day = data["day"]
        self._days_per_turn = data["days_per_turn"]
        self._start_year = data["start_year"]
        self._rng = DeterministicRNG(0)
        self._rng.set_state(data["rng_state"])
        self._params = data["params"]
        self._map = WorldMap.from_dict(data["map"])
        self._towns = [Town.from_dict(item) for item in data["towns"]]
        self._industries = [Industry.from_dict(item) for item in data["industries"]]
        self._stations = {item["station_id"]: item for item in data["stations"]}
        self._depots = {item["depot_id"]: item for item in data["depots"]}
        self._vehicles = {item["vehicle_id"]: item for item in data["vehicles"]}
        self._rail = set(data["rail"])
        self._road = set(data["road"])
        self._signals = {int(key): value for key, value in data["signals"].items()}
        self._bridges = data["bridges"]
        self._tunnels = data["tunnels"]
        self._competitors = data["competitors"]
        self._company = data["company"]
        self._counters = data["counters"]
        self._events = data["events"]
        self._done = data["done"]
        self._termination_reason = data["termination_reason"]
        self._accounting = data.get("accounting", {})
        self._network_revision += 1
        self._distance_cache = {}
        self._distance_cache_revision = -1
        # ``_scenario`` is not part of the snapshot: the runner always supplies it
        # alongside, and embedding it would duplicate the scenario definition.
        if self._scenario is None:
            self._scenario = _RestoredScenario(data.get("scenario_id", ""), data["params"])

    # -- hooks used by dynamics.py -----------------------------------------

    @property
    def company(self) -> dict[str, Any]:
        return self._company

    @property
    def industries(self) -> list[Industry]:
        return self._industries

    @property
    def towns(self) -> list[Town]:
        return self._towns

    @property
    def competitors(self) -> list[dict[str, Any]]:
        return self._competitors

    @property
    def params(self) -> dict[str, Any]:
        return self._params

    @property
    def world_map(self) -> WorldMap:
        return self._map

    @property
    def stations(self) -> dict[int, dict[str, Any]]:
        return self._stations


class _RestoredScenario:
    """Minimal stand-in when a snapshot is restored without its scenario object."""

    def __init__(self, scenario_id: str, params: dict[str, Any]) -> None:
        self.scenario_id = scenario_id
        self.params = params
        self.goal = params.get("goal", "")


def _normalise_orders(orders: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fill in order defaults so downstream code never checks for absence."""
    result = []
    for order in orders:
        result.append(
            {
                "station_id": order["station_id"],
                "flags": list(order.get("flags") or ["LOAD_ANY"]),
                "cargo": list(order.get("cargo") or []),
            }
        )
    return result


def _merge_parcels(parcels: list[dict[str, Any]], limit: int = 12) -> None:
    """Keep the parcel list bounded by merging the oldest entries.

    Without this, a long episode accumulates thousands of tiny parcels per
    station and snapshots grow without bound. Merging preserves the total amount
    and takes the amount-weighted mean origin and age, so revenue stays close to
    what per-parcel accounting would give.
    """
    if len(parcels) <= limit:
        return
    parcels.sort(key=lambda parcel: parcel["day"])
    overflow = parcels[: len(parcels) - limit + 1]
    del parcels[: len(overflow)]
    total = sum(parcel["amt"] for parcel in overflow)
    if total <= 0:
        return
    merged = {
        "c": overflow[0]["c"],
        "amt": total,
        "ox": int(sum(parcel["ox"] * parcel["amt"] for parcel in overflow) / total),
        "oy": int(sum(parcel["oy"] * parcel["amt"] for parcel in overflow) / total),
        "day": int(sum(parcel["day"] * parcel["amt"] for parcel in overflow) / total),
    }
    parcels.insert(0, merged)


def _tile_distance(ax: int, ay: int, bx: int, by: int) -> int:
    """Straight-line tile distance, rounded down.

    Used for cargo payment and catchment tests. Euclidean rather than Manhattan
    so diagonal hauls are not over-rewarded.
    """
    return int(math.hypot(ax - bx, ay - by))


def _snake(name: str) -> str:
    """``BuildRail`` -> ``build_rail``, for handler dispatch."""
    out: list[str] = []
    for index, character in enumerate(name):
        if character.isupper() and index:
            out.append("_")
        out.append(character.lower())
    return "".join(out)


__all__ = ["SimEnvironment", "DAYS_PER_YEAR", "DAYS_PER_MONTH"]
