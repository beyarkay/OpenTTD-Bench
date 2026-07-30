"""Adverse events, competitor behaviour and pre-built starting networks.

Kept separate from :mod:`benchmark.env.sim.adapter` because these are the parts
scenarios vary most: an adverse-event scenario differs from a startup scenario
only in what this module does. Everything here draws from RNG sub-streams passed
in by the adapter, so event timing is a deterministic function of the seed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...core.rng import DeterministicRNG
from .engines import available_engines

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters for type checkers
    from .adapter import SimEnvironment


# ==========================================================================
# Scheduled adverse events
# ==========================================================================


def apply_scheduled_events(
    env: "SimEnvironment", rng: DeterministicRNG, events: list[dict[str, Any]]
) -> None:
    """Run every scenario-configured world event for this turn."""
    _apply_economy_cycle(env, events)
    _close_industries(env, rng, events)
    _open_industries(env, rng, events)


def _apply_economy_cycle(env: "SimEnvironment", events: list[dict[str, Any]]) -> None:
    """Scale industry output by the scenario's boom/bust schedule.

    Recessions are scheduled by year rather than sampled, so "how does the model
    behave in a downturn" is a controlled comparison across models rather than a
    lottery over seeds.
    """
    recessions = env.params.get("recessions") or []
    if not recessions:
        return

    year = env.year
    # ``severity`` is the fraction of output removed at the trough.
    for window in recessions:
        start = int(window["start_year"])
        end = int(window["end_year"])
        if not start <= year <= end:
            continue
        severity = float(window.get("severity", 0.3))
        factor = 1.0 - severity
        for industry in env.industries:
            industry.output_factor = min(industry.output_factor, factor)
        if year == start and env.turn_index and _is_first_turn_of_year(env):
            events.append(
                {
                    "type": "recession_start",
                    "year": year,
                    "message": (
                        f"A recession began in {year}: industry output is down "
                        f"{int(severity * 100)}% until {end}."
                    ),
                }
            )
        return

    # Outside every recession window, output recovers gradually rather than
    # snapping back, so the agent sees a ramp it can plan around.
    for industry in env.industries:
        if industry.output_factor < 1.0:
            industry.output_factor = min(1.0, industry.output_factor + 0.06)


def _close_industries(
    env: "SimEnvironment", rng: DeterministicRNG, events: list[dict[str, Any]]
) -> None:
    """Close industries at the scenario's configured hazard rate.

    An industry an agent has invested in closing is the cleanest test of
    recovery: the sunk infrastructure is still there, but its purpose is gone.
    """
    rate = float(env.params.get("industry_closure_rate", 0.0))
    if rate <= 0:
        return

    minimum_open = int(env.params.get("minimum_open_industries", 4))
    open_industries = [industry for industry in env.industries if industry.open]
    if len(open_industries) <= minimum_open:
        return

    # Served industries are deliberately *more* likely to close: the scenario is
    # testing recovery, and closing an unserved industry the agent never touched
    # would be a non-event.
    for industry in open_industries:
        served = bool(env._stations_covering(industry.x, industry.y))
        hazard = rate * (1.8 if served else 0.6)
        if not rng.chance(hazard):
            continue
        industry.open = False
        industry.closed_turn = env.turn_index
        events.append(
            {
                "type": "industry_closed",
                "industry_id": industry.industry_id,
                "served": served,
                "message": (
                    f"{industry.name} at {industry.x},{industry.y} has closed down"
                    + (" - stations serving it will stop receiving its cargo." if served else ".")
                ),
            }
        )
        if len([i for i in env.industries if i.open]) <= minimum_open:
            return


def _open_industries(
    env: "SimEnvironment", rng: DeterministicRNG, events: list[dict[str, Any]]
) -> None:
    """Reopen closed industries at a slower rate, so the map is not one-way."""
    rate = float(env.params.get("industry_opening_rate", 0.0))
    if rate <= 0:
        return
    for industry in env.industries:
        if industry.open or not rng.chance(rate):
            continue
        industry.open = True
        industry.closed_turn = None
        industry.output_factor = 0.6
        events.append(
            {
                "type": "industry_opened",
                "industry_id": industry.industry_id,
                "message": f"{industry.name} at {industry.x},{industry.y} has reopened.",
            }
        )


def _is_first_turn_of_year(env: "SimEnvironment") -> bool:
    from .adapter import DAYS_PER_YEAR

    return env._day % DAYS_PER_YEAR < env._days_per_turn


# ==========================================================================
# Competitors
# ==========================================================================


def step_competitors(
    env: "SimEnvironment", rng: DeterministicRNG, events: list[dict[str, Any]]
) -> None:
    """Advance every rival company by one turn.

    Rivals are not full agents. They are deterministic pressure: they claim
    catchments (taking a share of cargo the player would otherwise collect) and
    grow their company value on a schedule set by their skill. That is enough to
    make the "recovery after competitor expansion" and relative-standing metrics
    meaningful without the cost and nondeterminism of running real opponents.
    """
    if not env.competitors:
        return

    expansion_rate = float(env.params.get("competitor_expansion_rate", 0.35))

    for rival in env.competitors:
        skill = rival["skill"]

        # Growth is proportional to how much of the map the rival has claimed,
        # so an unopposed rival compounds and a contained one stagnates.
        claims = len(rival["claimed_industries"]) + len(rival["claimed_towns"])
        growth = 0.012 + 0.010 * skill * claims
        rival["value"] = int(rival["value"] * (1.0 + growth))

        if not rng.chance(expansion_rate * skill):
            continue

        target = _pick_competitor_target(env, rng, rival)
        if target is None:
            continue
        kind, x, y, name = target
        if kind == "industry":
            rival["claimed_industries"].append([x, y])
        else:
            rival["claimed_towns"].append([x, y])
        rival["stations"] += 1
        rival["vehicles"] += 1 + int(skill * 2)
        events.append(
            {
                "type": "competitor_expansion",
                "company_id": rival["company_id"],
                "message": f"{rival['name']} opened a station near {name}, competing for its cargo.",
            }
        )


def _pick_competitor_target(
    env: "SimEnvironment", rng: DeterministicRNG, rival: dict[str, Any]
) -> tuple[str, int, int, str] | None:
    """Choose where a rival expands next.

    Skilled rivals target what the player is already serving, which is what makes
    the competitive scenarios adversarial rather than merely parallel.
    """
    claimed = {tuple(claim) for claim in rival["claimed_industries"] + rival["claimed_towns"]}
    contest_player = rng.chance(rival["skill"])

    industry_options = [
        ("industry", industry.x, industry.y, industry.name)
        for industry in env.industries
        if industry.open and (industry.x, industry.y) not in claimed
        and (bool(env._stations_covering(industry.x, industry.y)) == contest_player)
    ]
    town_options = [
        ("town", town.x, town.y, town.name)
        for town in env.towns
        if (town.x, town.y) not in claimed
        and (bool(env._stations_covering(town.x, town.y)) == contest_player)
    ]
    options = industry_options + town_options
    if not options:
        return None
    options.sort(key=lambda option: (option[0], option[1], option[2]))
    return rng.choice(options)


# ==========================================================================
# Pre-built starting networks
# ==========================================================================


def prebuild_network(
    env: "SimEnvironment", rng: DeterministicRNG, profile: str, params: dict[str, Any]
) -> None:
    """Give the company a starting network built by "someone else".

    Late-game, recovery and expansion scenarios need the agent to inherit
    decisions rather than a blank map. The network is built by issuing ordinary
    actions through :meth:`SimEnvironment.apply`, so a pre-built start can never
    contain a state the agent itself could not have produced -- and any bug here
    surfaces as a rejected action rather than a corrupt world.

    Construction is funded from a temporary budget, then cash is set to the
    scenario's documented ``starting_cash``. Infrastructure spend is retained, so
    the inherited network still counts towards company value.
    """
    builders = {
        "profitable": _prebuild_profitable,
        "poor": _prebuild_poor,
        "mixed": _prebuild_mixed,
    }
    builder = builders.get(profile)
    if builder is None:
        raise ValueError(f"unknown prebuilt profile {profile!r}; expected one of {sorted(builders)}")

    original_cash = env.company["cash"]
    env.company["cash"] = int(params.get("prebuild_budget", 12_000_000))
    try:
        builder(env, rng, params)
    finally:
        env.company["cash"] = original_cash
        # Construction during prebuild must not count as the agent's own spend
        # when computing per-turn profit, so the turn accumulators are cleared.
        env.company["costs_this_turn"] = 0
        env.company["revenue_this_turn"] = 0
        env.company["costs_this_year"] = 0
        env.company["revenue_this_year"] = 0


def _prebuild_profitable(env: "SimEnvironment", rng: DeterministicRNG, params: dict[str, Any]) -> None:
    """A sound, connected road network linking towns to industries."""
    routes = int(params.get("prebuild_routes", 3))
    for _ in range(routes):
        _build_road_route(env, rng, quality="good")


def _prebuild_poor(env: "SimEnvironment", rng: DeterministicRNG, params: dict[str, Any]) -> None:
    """A network of plausible but bad decisions, for recovery scenarios.

    Specifically: stations with no track between them, vehicles carrying cargo
    nobody accepts, and depots stranded away from the network. Each is a mistake
    a real agent makes, and each is repairable -- which is the point.
    """
    routes = int(params.get("prebuild_routes", 4))
    for index in range(routes):
        _build_road_route(env, rng, quality="good" if index == 0 else "broken")

    # A few stations built in the middle of nowhere: pure sunk cost.
    for _ in range(int(params.get("prebuild_orphan_stations", 3))):
        tile = _random_land_tile(env, rng)
        if tile is None:
            continue
        env.apply({"action": "BuildStation", "tile": list(tile), "kind": "TRUCK"})


def _prebuild_mixed(env: "SimEnvironment", rng: DeterministicRNG, params: dict[str, Any]) -> None:
    """One good route and one broken one: the agent must tell them apart."""
    _build_road_route(env, rng, quality="good")
    _build_road_route(env, rng, quality="broken")


def _build_road_route(env: "SimEnvironment", rng: DeterministicRNG, *, quality: str) -> None:
    """Build one town-to-industry road route.

    ``quality="good"`` connects the stations with track and gives the vehicle a
    valid two-stop order. ``quality="broken"`` deliberately omits the connecting
    road, so the vehicle exists, costs money and earns nothing.
    """
    pair = _pick_route_pair(env, rng)
    if pair is None:
        return
    (source_x, source_y, cargo), (dest_x, dest_y) = pair

    # Stations go on buildable land *within catchment* of the source and
    # destination, not on top of them -- an oil rig sits on water, and a town
    # centre is usually not the cheapest tile nearby.
    load_site = _station_site_near(env, source_x, source_y)
    drop_site = _station_site_near(env, dest_x, dest_y)
    if load_site is None or drop_site is None:
        return

    load_result = env.apply({"action": "BuildStation", "tile": list(load_site), "kind": "TRUCK"})
    drop_result = env.apply({"action": "BuildStation", "tile": list(drop_site), "kind": "TRUCK"})
    if not (load_result.ok and drop_result.ok):
        return
    source_x, source_y = load_site
    dest_x, dest_y = drop_site
    load_id = load_result.created["station_id"]
    drop_id = drop_result.created["station_id"]

    if quality == "good":
        if not _lay_road_between(env, (source_x, source_y), (dest_x, dest_y)):
            return

    depot_tile = _adjacent_land_tile(env, source_x, source_y)
    if depot_tile is None:
        return
    depot_result = env.apply({"action": "BuildDepot", "tile": list(depot_tile), "kind": "TRUCK"})
    if not depot_result.ok:
        return

    engines = [
        engine
        for engine in available_engines(env.year, ("TRUCK",))
        if cargo in engine.cargo
    ]
    if not engines:
        return
    engine = engines[0] if quality == "broken" else engines[-1]

    env.apply(
        {
            "action": "PurchaseVehicle",
            "depot_id": depot_result.created["depot_id"],
            "engine_id": engine.engine_id,
            "orders": [
                {"station_id": load_id, "flags": ["LOAD_ANY"], "cargo": [cargo]},
                {"station_id": drop_id, "flags": ["UNLOAD_ALL"]},
            ],
        }
    )


def _pick_route_pair(
    env: "SimEnvironment", rng: DeterministicRNG
) -> tuple[tuple[int, int, str], tuple[int, int]] | None:
    """Find a producer and a matching consumer to link."""
    producers = [
        (industry, cargo)
        for industry in env.industries
        if industry.open
        for cargo in sorted(industry.production)
    ]
    if not producers:
        return None
    producers.sort(key=lambda pair: (pair[0].industry_id, pair[1]))

    for _ in range(40):
        industry, cargo = rng.choice(producers)
        consumers = [
            (other.x, other.y)
            for other in env.industries
            if other.open and cargo in other.accepts and other.industry_id != industry.industry_id
        ]
        if cargo in ("PASS", "MAIL", "GOOD"):
            consumers += [(town.x, town.y) for town in env.towns]
        if not consumers:
            continue
        consumers.sort()
        destination = rng.choice(consumers)
        # A route needs some length to be worth anything, but not so much that
        # the prebuild spends its whole budget on one road.
        distance = max(abs(industry.x - destination[0]), abs(industry.y - destination[1]))
        if 6 <= distance <= 26:
            return (industry.x, industry.y, cargo), destination
    return None


def _lay_road_between(env: "SimEnvironment", start: tuple[int, int], end: tuple[int, int]) -> bool:
    """Lay an L-shaped road, routing around water where possible.

    Returns ``False`` when water blocks both L-shaped variants; the caller then
    abandons the route rather than leaving a half-built one.
    """
    for corner in ((end[0], start[1]), (start[0], end[1])):
        first = env.apply({"action": "BuildRoad", "from": list(start), "to": list(corner)})
        if not first.ok and "already carries" not in first.reason:
            continue
        second = env.apply({"action": "BuildRoad", "from": list(corner), "to": list(end)})
        if second.ok or "already carries" in second.reason:
            return True
    return False


def _station_site_near(env: "SimEnvironment", x: int, y: int, radius: int = 3) -> tuple[int, int] | None:
    """A free, buildable land tile close enough to ``(x, y)`` to have it in catchment.

    Searched nearest-first and deterministically (ties broken by coordinate), so
    the same map always yields the same site.
    """
    candidates: list[tuple[int, int, int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            tile_x, tile_y = x + dx, y + dy
            if not env.world_map.in_bounds(tile_x, tile_y):
                continue
            if not env.world_map.is_land(tile_x, tile_y):
                continue
            if env._station_at(tile_x, tile_y) is not None or env._depot_at(tile_x, tile_y) is not None:
                continue
            candidates.append((abs(dx) + abs(dy), tile_x, tile_y, 0))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1], candidates[0][2]


def _adjacent_land_tile(env: "SimEnvironment", x: int, y: int) -> tuple[int, int] | None:
    from .world import neighbours

    for nx, ny in neighbours(x, y):
        if (
            env.world_map.in_bounds(nx, ny)
            and env.world_map.is_land(nx, ny)
            and env._station_at(nx, ny) is None
            and env._depot_at(nx, ny) is None
        ):
            return nx, ny
    return None


def _random_land_tile(env: "SimEnvironment", rng: DeterministicRNG) -> tuple[int, int] | None:
    for _ in range(200):
        x = rng.randint(0, env.world_map.width - 1)
        y = rng.randint(0, env.world_map.height - 1)
        if env.world_map.is_land(x, y) and env._station_at(x, y) is None and env._depot_at(x, y) is None:
            return x, y
    return None
