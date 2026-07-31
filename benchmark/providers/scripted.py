"""Providers that need no network: a scripted mock and a heuristic baseline.

Both exist for real reasons, not just convenience.

:class:`MockProvider` replays a fixed list of responses, so the runner, the
validator, the metric functions and the report generator can all be tested
end-to-end and asserted byte-for-byte in CI.

:class:`HeuristicProvider` is a documented **baseline**. Publishing model scores
without one is close to meaningless: a reader cannot tell whether a company value
of £2M reflects genuine strategy or is what any rule-following agent achieves on
that map. It also proves something structural -- it plays using *only* the text of
the prompt, parsing the observation back out of it. If the heuristic can play, the
prompt provably contains everything an agent needs, with no hidden channel.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from ..core.jsonio import dumps, loads
from ..core.rng import DeterministicRNG
from .base import (
    Completion,
    InferenceParams,
    Message,
    Provider,
    ProviderCapabilities,
    ProviderError,
    Usage,
    estimate_tokens,
)

#: The prompt wraps the observation in these markers so a text-only agent can
#: recover it. Kept in sync with :mod:`benchmark.prompts.builder`.
STATE_PATTERN = re.compile(r"<state>\s*(\{.*?\})\s*</state>", re.DOTALL)


class MockProvider(Provider):
    """Replays a fixed sequence of responses."""

    name = "mock"

    def __init__(self, model: str = "mock", **options: Any) -> None:
        super().__init__(model, **options)
        responses = options.get("responses") or []
        if isinstance(responses, str):
            responses = [responses]
        self._responses: list[str] = [
            text if isinstance(text, str) else dumps(text) for text in responses
        ]
        #: When exhausted, repeat the last response instead of failing. Useful for
        #: "then do nothing forever" test scripts.
        self._repeat_last = bool(options.get("repeat_last", True))
        self._index = 0
        self.calls: list[list[Message]] = []

    def generate(self, messages: list[Message], params: InferenceParams) -> Completion:
        self.calls.append(list(messages))
        if self._index < len(self._responses):
            text = self._responses[self._index]
            self._index += 1
        elif self._responses and self._repeat_last:
            text = self._responses[-1]
        else:
            raise ProviderError(
                f"MockProvider ran out of scripted responses after {self._index} calls"
            )
        prompt_text = "\n".join(message.content for message in messages)
        return Completion(
            text=text,
            usage=Usage(
                input_tokens=estimate_tokens(prompt_text),
                output_tokens=estimate_tokens(text),
            ),
            latency_ms=0,
            finish_reason="stop",
            request_id=f"mock-{self._index}",
            raw={"mock": True, "index": self._index},
        )

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_temperature=True,
            supports_top_p=True,
            supports_seed=True,
            supports_json_mode=True,
            supports_thinking=True,
            supports_streaming=False,
        )

    def cost(self, usage: Usage) -> float:
        return 0.0

    def token_count(self, text: str) -> int:
        return estimate_tokens(text)

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "endpoint": None,
            "scripted_responses": len(self._responses),
            "capabilities": self.capabilities().to_dict(),
            "pricing": {"as_of": None, "pricing_known": True, "price": None},
        }


class HeuristicProvider(Provider):
    """A deterministic rule-based player, for use as a published baseline.

    The strategy, in priority order:

    1. **Repair** -- a vehicle whose route is broken is worth more than a new one,
       so missing track between consecutive stops gets built first.
    2. **Exploit** -- if a connected pair of stations has no vehicles serving it,
       buy some.
    3. **Expand** -- otherwise connect the best unserved producer/consumer pair.
    4. **Finance** -- borrow only when a concrete purchase is blocked, and repay
       when cash is comfortable, so interest is not paid for nothing.

    Deliberately not clever: no network topology planning, no timing of engine
    generations, no reaction to competitors. That is the point -- it marks the
    floor that strategic behaviour has to clear.
    """

    name = "heuristic"

    #: Cash kept back so a downturn does not immediately bankrupt the company.
    CASH_RESERVE = 25_000

    #: OpenTTD's default station catchment. Used to work out which industries a
    #: station can actually collect from, since the observation reports industry
    #: and station tiles but no membership between them.
    CATCHMENT_TILES = 4

    #: Vehicles the baseline aims to put on each route. A route worked by one
    #: vehicle rarely covers its own maintenance, so this is budgeted for before
    #: the route is built rather than bought later out of whatever is left.
    #: Upper bound on vehicles bought for one route in a single turn. The
    #: actual count is derived from waiting volume; this only stops a single
    #: turn from spending everything on one route.
    VEHICLES_PER_ROUTE = 8

    def __init__(self, model: str = "heuristic-v1", **options: Any) -> None:
        super().__init__(model, **options)
        self.aggression = float(options.get("aggression", 0.5))
        self._calls = 0

    # -- Provider interface ------------------------------------------------

    def generate(self, messages: list[Message], params: InferenceParams) -> Completion:
        self._calls += 1
        prompt_text = "\n".join(message.content for message in messages)
        state = self._extract_state(prompt_text)
        response = (
            {"thoughts": "Could not read the observation from the prompt.", "actions": []}
            if state is None
            else self._decide(state)
        )
        text = dumps(response, indent=None)
        return Completion(
            text=text,
            usage=Usage(
                input_tokens=estimate_tokens(prompt_text), output_tokens=estimate_tokens(text)
            ),
            latency_ms=0,
            finish_reason="stop",
            request_id=f"heuristic-{self._calls}",
            raw={"heuristic": True, "call": self._calls},
        )

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_temperature=False,
            supports_top_p=False,
            supports_seed=True,
            supports_json_mode=True,
            supports_thinking=False,
            supports_streaming=False,
        )

    def cost(self, usage: Usage) -> float:
        return 0.0

    def token_count(self, text: str) -> int:
        return estimate_tokens(text)

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "endpoint": None,
            "aggression": self.aggression,
            "capabilities": self.capabilities().to_dict(),
            "pricing": {"as_of": None, "pricing_known": True, "price": None},
        }

    # -- strategy ----------------------------------------------------------

    @staticmethod
    def _extract_state(prompt: str) -> dict[str, Any] | None:
        matches = STATE_PATTERN.findall(prompt)
        if not matches:
            return None
        try:
            # The last block is the current turn; earlier ones may be memory.
            parsed = loads(matches[-1])
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _decide(self, state: dict[str, Any]) -> dict[str, Any]:
        rng = DeterministicRNG(f"heuristic:{state.get('turn', 0)}:{state.get('date', '')}")
        budget = int(state.get("cash", 0)) - self.CASH_RESERVE

        for step in (self._repair_routes, self._staff_routes, self._expand):
            actions, note = step(state, budget, rng)
            if actions:
                return {
                    "thoughts": note,
                    "plan": {"horizon_turns": 6, "goals": [note]},
                    "actions": actions,
                }

        repay = self._repay(state)
        if repay:
            return {
                "thoughts": "Nothing worth building; repaying loan to cut interest.",
                "plan": {"horizon_turns": 6, "goals": ["reduce debt"]},
                "actions": repay,
            }
        return {
            "thoughts": "Network is served and cash is committed; waiting for revenue.",
            "plan": {"horizon_turns": 6, "goals": ["accumulate cash"]},
            "actions": [{"action": "SkipTurn", "reason": "waiting for revenue to accumulate"}],
        }

    def _repair_routes(
        self, state: dict[str, Any], budget: int, rng: DeterministicRNG
    ) -> tuple[list[dict[str, Any]], str]:
        """Lay missing track for the first vehicle with an unreachable stop."""
        stations = {station["station_id"]: station for station in state.get("stations", [])}
        for vehicle in state.get("vehicles", []):
            # There is no route_valid field, and defaulting it to True skipped
            # every vehicle, so this repair never ran. A vehicle that is running
            # but has not moved and has earned nothing is the observable stand-in.
            stuck = (
                vehicle.get("state") in ("RUNNING", "STOPPED")
                and not int(vehicle.get("current_speed", 0) or 0)
                and not int(vehicle.get("profit_this_year", 0) or 0)
            )
            if not stuck:
                continue
            orders = vehicle.get("orders") or []
            if len(orders) < 2:
                continue
            mode = "RAIL" if vehicle.get("kind") == "TRAIN" else "ROAD"
            for index in range(len(orders)):
                first = stations.get(orders[index]["station_id"])
                second = stations.get(orders[(index + 1) % len(orders)]["station_id"])
                if not first or not second or first is second:
                    continue
                if second["station_id"] in (first.get("connected_to") or []):
                    continue
                actions = self._connect(
                    first["tile"],
                    second["tile"],
                    mode,
                    list((state.get("map") or {}).get("terrain") or []),
                )
                if actions:
                    return actions, (
                        f"Repairing {vehicle['name']}: connecting {first['name']} to {second['name']}."
                    )
        return [], ""

    def _staff_routes(
        self, state: dict[str, Any], budget: int, rng: DeterministicRNG
    ) -> tuple[list[dict[str, Any]], str]:
        """Buy vehicles for a pair of this company's stations that nothing serves.

        OpenTTD has no notion of two stations being "connected", so the pair is
        found by what is in range of each instead: a station beside a producer and
        a station beside a consumer of the same cargo. That is the only reason
        this baseline ever builds a pair, so the inference is sound.

        It buys before any cargo is waiting, deliberately. An industry sends
        nothing to a station until a vehicle has called there to load, so holding
        out for waiting cargo first is a deadlock -- which is exactly what the
        previous version did, and why the baseline never bought a single vehicle.
        """
        # How many vehicles already call at each station, rather than merely
        # whether any does. Treating one truck as "served" left 769 units of coal
        # stacked at a station behind two vehicles while the baseline went off and
        # opened a fifth route.
        serving: dict[int, int] = {}
        for vehicle in state.get("vehicles", []):
            for station_id in {
                order["station_id"] for order in (vehicle.get("orders") or [])
            }:
                serving[station_id] = serving.get(station_id, 0) + 1

        depots = [depot for depot in state.get("depots", []) if depot.get("kind") == "TRUCK"]
        stations = [
            station
            for station in state.get("stations", [])
            if "TRUCK" in (station.get("kinds") or [station.get("kind")])
        ]
        if not depots or len(stations) < 2:
            return [], ""

        industries = state.get("industries") or []

        def in_range(tile: Sequence[int]) -> list[dict[str, Any]]:
            return [
                industry
                for industry in industries
                if industry.get("tile")
                and max(
                    abs(int(industry["tile"][0]) - int(tile[0])),
                    abs(int(industry["tile"][1]) - int(tile[1])),
                )
                <= self.CATCHMENT_TILES
            ]

        supplies = {
            station["station_id"]: {
                cargo
                for industry in in_range(station["tile"])
                for cargo in (industry.get("produces") or {})
            }
            for station in stations
        }
        accepts = {
            station["station_id"]: {
                cargo
                for industry in in_range(station["tile"])
                for cargo in (industry.get("accepts") or [])
            }
            for station in stations
        }

        # Worst backlog first, so the station drowning in cargo is reinforced
        # before an untouched one is opened.
        def backlog(station: dict[str, Any]) -> int:
            return sum(int(amount) for amount in (station.get("waiting") or {}).values())

        for load in sorted(stations, key=lambda s: -backlog(s)):
            running = serving.get(load["station_id"], 0)
            for drop in stations:
                if drop["station_id"] == load["station_id"]:
                    continue
                shared = sorted(supplies[load["station_id"]] & accepts[drop["station_id"]])
                if not shared:
                    continue
                cargo = shared[0]
                engine = self._pick_engine(state, "TRUCK", cargo)
                if engine is None:
                    continue

                # One vehicle to open the route, then as many more as the backlog
                # OpenTTD reports warrants, less those already running it.
                waiting = int((load.get("waiting") or {}).get(cargo, 0))
                warranted = max(1, waiting // max(1, int(engine["capacity"])))
                wanted = min(self.VEHICLES_PER_ROUTE, warranted) - running
                if wanted < 1:
                    continue

                affordable = int(budget // max(1, engine["cost"]))
                if affordable < 1:
                    return self._borrow(state, engine["cost"]), "Borrowing to buy a first vehicle."
                count = max(1, min(wanted, affordable))
                depot = min(depots, key=lambda d: _distance(d["tile"], load["tile"]))
                return (
                    [
                        {
                            "action": "PurchaseVehicle",
                            "depot_id": depot["depot_id"],
                            "engine_id": engine["engine_id"],
                            "count": count,
                            "cargo": cargo,
                            "orders": [
                                {"station_id": load["station_id"], "flags": ["LOAD_FULL"]},
                                {"station_id": drop["station_id"], "flags": ["UNLOAD_ALL"]},
                            ],
                        }
                    ],
                    f"Running {cargo} from {load['name']} to {drop['name']} "
                    f"with {count} vehicle(s).",
                )
        return [], ""

    def _expand(
        self, state: dict[str, Any], budget: int, rng: DeterministicRNG
    ) -> tuple[list[dict[str, Any]], str]:
        """Connect the best unserved producer to a matching consumer."""
        pair = self._best_pair(state)
        if pair is None:
            return [], ""
        source, destination, cargo = pair

        # A route costs two stations, a depot, the road between them -- *and* the
        # vehicles to work it. Budgeting only for the concrete is the classic way
        # to end up with an unstaffed network that bleeds maintenance, so the
        # estimate includes a full complement of vehicles up front.
        costs = state.get("construction_costs", {})
        engine = self._pick_engine(state, "TRUCK", cargo)
        # Budget for a workable starter complement, not the maximum.
        vehicle_cost = int(engine["cost"]) * 3 if engine else 30_000
        estimate = (
            2 * int(costs.get("station", {}).get("TRUCK", 2600))
            + int(costs.get("depot", {}).get("TRUCK", 3300))
            + int(costs.get("road_per_tile", 420)) * _distance(source, destination) * 2
            + vehicle_cost
        )
        if budget < estimate:
            borrow = self._borrow(state, estimate)
            if borrow:
                return borrow, "Borrowing to fund the next route and its vehicles."
            return [], ""

        actions: list[dict[str, Any]] = [
            {"action": "BuildStation", "tile": source, "kind": "TRUCK"},
            {"action": "BuildStation", "tile": destination, "kind": "TRUCK"},
        ]
        terrain = list((state.get("map") or {}).get("terrain") or [])
        actions.extend(self._connect(source, destination, "ROAD", terrain))

        # The depot needs its own buildable tile, so the two station tiles just
        # claimed are treated as occupied when choosing it.
        map_info = state.get("map", {})
        occupied = _occupied_tiles(state) | {tuple(source), tuple(destination)}
        depot_tile = _free_tile(
            source,
            occupied,
            int(map_info.get("width", 64)),
            int(map_info.get("height", 64)),
            radius=2,
            terrain=terrain,
        )
        if depot_tile is not None:
            actions.append({"action": "BuildDepot", "tile": depot_tile, "kind": "TRUCK"})
            # A depot beside the road is not a depot on the road. Without this the
            # vehicles bought here have nowhere to drive out to.
            actions.append(
                {"action": "ConnectRoad", "from": depot_tile, "to": list(source)}
            )
        return actions, f"Opening a {cargo} route between {source} and {destination}."

    def _best_pair(
        self, state: dict[str, Any]
    ) -> tuple[list[int], list[int], str] | None:
        """Find a producer/consumer pair worth connecting.

        Scored as ``production_rate * distance ** 0.75``. That is the shape of
        revenue when a route is production-limited, which most are: payment per
        unit rises with haul length while the volume available is fixed by the
        industry, so the longer haul wins. Ties break on identifiers, keeping the
        choice stable for a given observation.
        """
        occupied = _occupied_tiles(state)
        map_info = state.get("map", {})
        width = int(map_info.get("width", 64))
        height = int(map_info.get("height", 64))
        terrain = list(map_info.get("terrain") or [])

        # Every industry OpenTTD reports exists; a closed one is simply absent
        # from the observation, so there is no flag to filter on.
        industries = list(state.get("industries", []))
        candidates: list[tuple[float, int, int, list[int], list[int], str]] = []

        for producer in industries:
            # An industry already inside a station's catchment needs no second
            # station. Without this the highest-producing industry attracts a
            # new station every few turns, and the map's other sources are
            # never touched.
            if producer.get("served_by"):
                continue
            for cargo, production in sorted((producer.get("produces") or {}).items()):
                rate = _production_rate(production)
                if rate <= 0:
                    continue
                sinks: list[tuple[list[int], int]] = [
                    (consumer["tile"], consumer["industry_id"])
                    for consumer in industries
                    if cargo in (consumer.get("accepts") or [])
                    and consumer["industry_id"] != producer["industry_id"]
                ]
                if cargo in ("PASS", "MAIL", "GOOD"):
                    sinks += [(town["tile"], 10_000 + town["town_id"]) for town in state.get("towns", [])]
                for sink_tile, sink_id in sinks:
                    distance = _distance(producer["tile"], sink_tile)
                    if not 6 <= distance <= 34:
                        continue
                    load = _free_tile(producer["tile"], occupied, width, height, terrain=terrain)
                    drop = _free_tile(sink_tile, occupied, width, height, terrain=terrain)
                    if load is None or drop is None:
                        continue
                    # A route is only worth opening if a land path plausibly
                    # exists; an L-shaped road across a lake never will.
                    if not _land_path_exists(load, drop, terrain):
                        continue
                    score = rate * (distance ** 0.75)
                    candidates.append(
                        (-score, producer["industry_id"], sink_id, load, drop, cargo)
                    )
        if not candidates:
            return None
        candidates.sort()
        _, _, _, load, drop, cargo = candidates[0]
        return load, drop, cargo

    @staticmethod
    def _connect(
        start: Sequence[int],
        end: Sequence[int],
        mode: str,
        terrain: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Join two tiles, letting OpenTTD's pathfinder do the routing for road.

        The L-shaped pair of BuildRoad segments this used to emit could not work:
        road cannot be laid out of a bay truck stop at all, so both segments were
        refused and the baseline left every station it built unconnected. Rail
        still uses the L, because ConnectRoad is road-only.
        """
        if mode != "RAIL":
            return [{"action": "ConnectRoad", "from": list(start), "to": list(end)}]

        action = "BuildRail"
        corners = [[end[0], start[1]], [start[0], end[1]]]
        if terrain:
            viable = [
                corner
                for corner in corners
                if _straight_is_land(start, corner, terrain)
                and _straight_is_land(corner, end, terrain)
            ]
            if not viable:
                return []
            corners = viable

        corner = corners[0]
        segments: list[dict[str, Any]] = []
        if corner != list(start):
            segments.append({"action": action, "from": list(start), "to": corner})
        if list(end) != corner:
            segments.append({"action": action, "from": corner, "to": list(end)})
        return segments

    @staticmethod
    def _pick_engine(state: dict[str, Any], kind: str, cargo: str) -> dict[str, Any] | None:
        """The highest-capacity available engine of ``kind`` that carries ``cargo``."""
        # Equality, not `in`: an engine's cargo is one label, and a containment
        # test matches GOOD against GOODS and picks a lorry that cannot carry it.
        options = [
            engine
            for engine in state.get("available_engines", [])
            if engine.get("kind") == kind and engine.get("cargo") == cargo
        ]
        if not options:
            return None
        return max(options, key=lambda engine: (engine["capacity"], engine["engine_id"]))

    def _borrow(self, state: dict[str, Any], needed: int) -> list[dict[str, Any]]:
        """Draw down just enough loan to cover ``needed``, if the facility allows."""
        headroom = int(state.get("max_loan", 0)) - int(state.get("loan", 0))
        shortfall = needed + self.CASH_RESERVE - int(state.get("cash", 0))
        amount = min(headroom, max(0, shortfall))
        if amount <= 0:
            return []
        return [{"action": "TakeLoan", "amount": amount}]

    def _repay(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        """Repay loan when cash comfortably exceeds the reserve."""
        loan = int(state.get("loan", 0))
        spare = int(state.get("cash", 0)) - self.CASH_RESERVE * 4
        amount = min(loan, spare)
        if amount <= 0:
            return []
        return [{"action": "RepayLoan", "amount": amount}]


def _distance(a: Sequence[int], b: Sequence[int]) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _production_rate(production: Any) -> float:
    """Units an industry put out last month.

    OpenTTD reports production as a block per cargo -- last month's output, how
    much of it was transported, how much is waiting -- so the rate has to be read
    out of it rather than off the cargo key.
    """
    if isinstance(production, dict):
        return float(production.get("last_month", 0) or 0)
    try:
        return float(production)
    except (TypeError, ValueError):
        return 0.0


def _terrain_at(terrain: Sequence[str], x: int, y: int) -> str:
    """Terrain code at a tile, or ``W`` when out of range.

    Treating unknown tiles as water is the conservative choice: it makes the
    baseline decline a site rather than propose a build that will be rejected.
    """
    if 0 <= y < len(terrain):
        row = terrain[y]
        if 0 <= x < len(row):
            return row[x]
    return "W"


def _occupied_tiles(state: dict[str, Any]) -> set[tuple[int, int]]:
    """Tiles nothing new can be built on.

    Industry and town tiles carry buildings, so OpenTTD refuses a station there
    with ``ERR_AREA_NOT_CLEAR``. The terrain grid does not say so -- it reports
    the land under the building -- so the baseline has to read the object lists
    instead. Building *on* the industry rather than beside it was what made every
    route this baseline proposed get rejected.
    """
    tiles: set[tuple[int, int]] = set()
    for group in ("stations", "depots", "industries", "towns"):
        for entry in state.get(group) or []:
            tile = entry.get("tile")
            if isinstance(tile, (list, tuple)) and len(tile) == 2:
                tiles.add((int(tile[0]), int(tile[1])))
    return tiles


def _free_tile(
    around: Sequence[int],
    occupied: set[tuple[int, int]],
    width: int,
    height: int,
    radius: int = 3,
    *,
    terrain: Sequence[str] = (),
) -> list[int] | None:
    """The cheapest nearby buildable, unoccupied tile, searched nearest-first.

    Reads the terrain grid from the observation, so the baseline does not propose
    builds on water. Ties break on coordinates, keeping the choice stable.
    """
    cost_order = {"F": 0, "R": 1, "H": 2, "M": 3}
    best: list[tuple[int, int, int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x, y = around[0] + dx, around[1] + dy
            if not (0 <= x < width and 0 <= y < height):
                continue
            if (x, y) in occupied:
                continue
            code = _terrain_at(terrain, x, y) if terrain else "F"
            if code == "W":
                continue
            best.append((abs(dx) + abs(dy), cost_order.get(code, 4), x, y))
    if not best:
        return None
    best.sort()
    return [best[0][2], best[0][3]]


def _land_path_exists(start: Sequence[int], end: Sequence[int], terrain: Sequence[str]) -> bool:
    """Whether either L-shaped route between two tiles stays on land.

    The baseline only builds straight segments, so this is exactly the question
    it needs answered -- not general reachability.
    """
    if not terrain:
        return True
    for corner in ((end[0], start[1]), (start[0], end[1])):
        if _straight_is_land(start, corner, terrain) and _straight_is_land(corner, end, terrain):
            return True
    return False


def _straight_is_land(start: Sequence[int], end: Sequence[int], terrain: Sequence[str]) -> bool:
    dx = (end[0] > start[0]) - (end[0] < start[0])
    dy = (end[1] > start[1]) - (end[1] < start[1])
    steps = max(abs(end[0] - start[0]), abs(end[1] - start[1]))
    for index in range(steps + 1):
        if _terrain_at(terrain, start[0] + dx * index, start[1] + dy * index) == "W":
            return False
    return True
