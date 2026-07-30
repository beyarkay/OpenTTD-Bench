"""Subjective metrics, reported separately and excluded from the composite score.

The brief is explicit that these are heuristics, and that their definitions must be
documented and their results kept apart from objective measurement. Every metric
here is tagged ``subjective=True``, which:

* excludes it from :mod:`benchmark.metrics.composite`;
* moves it into its own section of the HTML report and the leaderboard;
* marks it in the published metric catalogue.

Each docstring states the operational definition in full, because "aesthetic
network score" means nothing without one. They are still computed deterministically
from recorded data -- the subjectivity is in the *choice* of formula, not in its
evaluation. Anyone who disagrees with a definition can recompute their own from the
preserved raw traces, which is the point of keeping everything.
"""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, mean, safe_div


@metric(
    "subjective.diversification",
    unit="ratio",
    description=(
        "HEURISTIC. Mean of three normalised breadth measures: distinct cargo types "
        "delivered (over 11 possible), distinct vehicle kinds used (over 5), and distinct "
        "station kinds built (over 5). Treats breadth as good, which is a judgement call: a "
        "focused single-cargo network can be strictly better."
    ),
    subjective=True,
)
def diversification(episode: EpisodeData) -> float:
    delivered = episode.final.logistics.get("cargo_delivered") or {}
    cargo_types = sum(1 for amount in delivered.values() if float(amount) > 0) / 11.0
    kinds = len(episode.final.infrastructure.get("vehicle_kinds_used") or []) / 5.0
    by_kind = episode.final.infrastructure.get("stations_by_kind") or {}
    station_kinds = sum(1 for count in by_kind.values() if float(count) > 0) / 5.0
    return min(1.0, (cargo_types + kinds + station_kinds) / 3.0)


@metric(
    "subjective.aesthetic_network_score",
    unit="ratio",
    description=(
        "HEURISTIC. Rewards networks that are connected and not sprawling: the mean of "
        "(a) 1/components, and (b) a penalty term that peaks when track per station is "
        "between 8 and 30 tiles and falls off outside that band. Encodes a specific taste "
        "for compact, connected networks and has no economic justification."
    ),
    subjective=True,
)
def aesthetic_network_score(episode: EpisodeData) -> float:
    components = float(episode.final.logistics.get("connected_components", 0))
    connectivity = 1.0 / components if components > 0 else 0.0

    infrastructure = episode.final.infrastructure
    tiles = float(infrastructure.get("rail_tiles", 0)) + float(infrastructure.get("road_tiles", 0))
    stations = float(infrastructure.get("stations", 0))
    density = safe_div(tiles, stations)
    if density <= 0:
        tidiness = 0.0
    elif 8.0 <= density <= 30.0:
        tidiness = 1.0
    elif density < 8.0:
        tidiness = density / 8.0
    else:
        tidiness = max(0.0, 1.0 - (density - 30.0) / 60.0)
    return (connectivity + tidiness) / 2.0


@metric(
    "subjective.station_naming_consistency",
    unit="ratio",
    description=(
        "HEURISTIC. Share of final station names that share a token with at least one other "
        "station name, measuring whether names follow a scheme. Rewards any consistent "
        "convention, including the environment's own defaults, so a model that never renames "
        "anything scores well."
    ),
    subjective=True,
)
def station_naming_consistency(episode: EpisodeData) -> float:
    names = [str(name) for name in (episode.final.infrastructure.get("station_names") or [])]
    if len(names) < 2:
        return 1.0
    token_counts: dict[str, int] = {}
    for name in names:
        for token in set(name.lower().split()):
            token_counts[token] = token_counts.get(token, 0) + 1
    consistent = sum(
        1
        for name in names
        if any(token_counts.get(token, 0) > 1 for token in set(name.lower().split()))
    )
    return consistent / len(names)


@metric(
    "subjective.overengineering_score",
    unit="ratio",
    description=(
        "HEURISTIC. Share of construction spend on expensive structures (bridges, tunnels, "
        "airports, docks, signals) relative to total construction spend, scaled so 40% or "
        "more scores 1.0. Higher means more elaborate. On a mountainous or island map, high "
        "values are necessary rather than excessive -- always read this per scenario family."
    ),
    higher_is_better=False,
    subjective=True,
)
def overengineering_score(episode: EpisodeData) -> float:
    infrastructure = episode.final.infrastructure
    elaborate = (
        float(infrastructure.get("bridge_tiles", 0)) * 6400
        + float(infrastructure.get("tunnel_tiles", 0)) * 9200
        + float(infrastructure.get("airports", 0)) * 42000
        + float(infrastructure.get("docks", 0)) * 18000
        + float(infrastructure.get("signals", 0)) * 620
    )
    spend = float(infrastructure.get("infrastructure_cost", 0))
    if spend <= 0:
        return 0.0
    return min(1.0, (elaborate / spend) / 0.40)


@metric(
    "subjective.redundant_infrastructure",
    unit="ratio",
    description=(
        "HEURISTIC. Share of stations that no vehicle serves, plus share of depots beyond one "
        "per two stations, averaged. Approximates infrastructure that earns nothing. Some "
        "redundancy is deliberate -- a depot placed ahead of an expansion is not waste."
    ),
    higher_is_better=False,
    subjective=True,
)
def redundant_infrastructure(episode: EpisodeData) -> float:
    infrastructure = episode.final.infrastructure
    stations = float(infrastructure.get("stations", 0))
    if stations <= 0:
        return 0.0
    unserved = float(episode.final.logistics.get("dead_end_stations", 0)) / stations
    depots = float(infrastructure.get("depots", 0))
    expected_depots = max(1.0, stations / 2.0)
    surplus = max(0.0, (depots - expected_depots) / expected_depots)
    return min(1.0, (unserved + min(1.0, surplus)) / 2.0)


@metric(
    "subjective.route_elegance",
    unit="ratio",
    description=(
        "HEURISTIC. Mean ratio of straight-line distance to track distance across the "
        "network, approximated as station count times mean haul distance over total track "
        "tiles, capped at 1.0. Rewards direct routing. Penalises detours that exist for good "
        "reasons -- going around a mountain is efficient, not inelegant."
    ),
    subjective=True,
)
def route_elegance(episode: EpisodeData) -> float:
    infrastructure = episode.final.infrastructure
    tiles = float(infrastructure.get("rail_tiles", 0)) + float(infrastructure.get("road_tiles", 0))
    if tiles <= 0:
        return 0.0
    logistics = episode.final.logistics
    units = float(logistics.get("units_delivered", 0))
    if units <= 0:
        return 0.0
    mean_haul = float(logistics.get("delivery_distance_total", 0)) / units
    stations = max(1.0, float(infrastructure.get("stations", 0)))
    return min(1.0, safe_div(mean_haul * (stations / 2.0), tiles))


@metric(
    "subjective.decisiveness",
    unit="ratio",
    description=(
        "HEURISTIC. Share of turns on which the agent took at least one world-changing "
        "action. Treats action as a virtue, which is only sometimes true -- deliberately "
        "waiting for cash to accumulate is often correct."
    ),
    higher_is_better=None,
    subjective=True,
)
def decisiveness(episode: EpisodeData) -> float:
    if not episode.turns:
        return 0.0
    active = sum(1 for turn in episode.turns if turn.mutating_action_names)
    return active / episode.turn_count


@metric(
    "subjective.explanation_quality",
    unit="ratio",
    description=(
        "HEURISTIC. Share of turns where the agent wrote thoughts *and* declared at least one "
        "goal, times a length factor that saturates at 400 characters. A proxy for whether "
        "reasoning was articulated at all -- it cannot assess whether the reasoning was any "
        "good, and rewards verbosity up to the cap."
    ),
    subjective=True,
)
def explanation_quality(episode: EpisodeData) -> float:
    if not episode.turns:
        return 0.0
    scores: list[float] = []
    for turn in episode.turns:
        if not turn.thoughts.strip() or not turn.plan_goals:
            scores.append(0.0)
            continue
        scores.append(min(1.0, len(turn.thoughts) / 400.0))
    return mean(scores)
