"""Infrastructure metrics: what was built."""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, safe_div


@metric("infrastructure.rail_length", unit="tiles", description="Rail tiles owned at the end.", higher_is_better=None)
def rail_length(episode: EpisodeData) -> float:
    return episode.final.infrastructure.get("rail_tiles", 0)


@metric("infrastructure.road_length", unit="tiles", description="Road tiles owned at the end.", higher_is_better=None)
def road_length(episode: EpisodeData) -> float:
    return episode.final.infrastructure.get("road_tiles", 0)


@metric(
    "infrastructure.track_length",
    unit="tiles",
    description="Total rail plus road tiles.",
    higher_is_better=None,
)
def track_length(episode: EpisodeData) -> float:
    infrastructure = episode.final.infrastructure
    return float(infrastructure.get("rail_tiles", 0)) + float(infrastructure.get("road_tiles", 0))


@metric("infrastructure.stations", unit="count", description="Stations owned at the end.", higher_is_better=None)
def stations(episode: EpisodeData) -> float:
    return episode.final.infrastructure.get("stations", 0)


@metric("infrastructure.depots", unit="count", description="Depots owned at the end.", higher_is_better=None)
def depots(episode: EpisodeData) -> float:
    return episode.final.infrastructure.get("depots", 0)


@metric("infrastructure.signals", unit="count", description="Signals placed.", higher_is_better=None)
def signals(episode: EpisodeData) -> float:
    return episode.final.infrastructure.get("signals", 0)


@metric("infrastructure.bridges", unit="count", description="Bridges built.", higher_is_better=None)
def bridges(episode: EpisodeData) -> float:
    return episode.final.infrastructure.get("bridges", 0)


@metric("infrastructure.tunnels", unit="count", description="Tunnels built.", higher_is_better=None)
def tunnels(episode: EpisodeData) -> float:
    return episode.final.infrastructure.get("tunnels", 0)


@metric("infrastructure.airports", unit="count", description="Airports built.", higher_is_better=None)
def airports(episode: EpisodeData) -> float:
    return episode.final.infrastructure.get("airports", 0)


@metric("infrastructure.docks", unit="count", description="Docks built.", higher_is_better=None)
def docks(episode: EpisodeData) -> float:
    return episode.final.infrastructure.get("docks", 0)


@metric(
    "infrastructure.vehicles",
    unit="count",
    description="Vehicles owned at the end.",
    higher_is_better=None,
)
def vehicles(episode: EpisodeData) -> float:
    return episode.final.logistics.get("vehicles", 0)


@metric(
    "infrastructure.infrastructure_cost",
    unit="GBP",
    description="Cumulative construction spend.",
    higher_is_better=None,
)
def infrastructure_cost(episode: EpisodeData) -> float:
    return episode.final.infrastructure.get("infrastructure_cost", 0)


@metric(
    "infrastructure.station_kind_diversity",
    unit="count",
    description="Number of distinct station kinds built (rail, bus, truck, airport, dock).",
)
def station_kind_diversity(episode: EpisodeData) -> float:
    by_kind = episode.final.infrastructure.get("stations_by_kind") or {}
    return sum(1 for count in by_kind.values() if float(count) > 0)


@metric(
    "infrastructure.track_per_station",
    unit="tiles",
    description=(
        "Track tiles per station. Very high values suggest sprawling routes; very low "
        "values suggest stations that are not connected to anything."
    ),
    higher_is_better=None,
)
def track_per_station(episode: EpisodeData) -> float:
    return safe_div(track_length(episode), float(episode.final.infrastructure.get("stations", 0)))
