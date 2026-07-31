"""Exploration metrics: how much of the map and technology the agent used."""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, safe_div


@metric("exploration.towns_served", unit="count", description="Towns with a station in range at the end.")
def towns_served(episode: EpisodeData) -> float:
    return episode.final.logistics.get("towns_served", 0)


@metric(
    "exploration.industries_connected",
    unit="count",
    description="Open industries with a station in range at the end.",
)
def industries_connected(episode: EpisodeData) -> float:
    return episode.final.logistics.get("industries_connected", 0)


@metric(
    "exploration.vehicle_types_used",
    unit="count",
    description="Distinct vehicle kinds in the final fleet (train, bus, truck, aircraft, ship).",
)
def vehicle_types_used(episode: EpisodeData) -> float:
    return len(episode.final.infrastructure.get("vehicle_kinds_used") or [])


@metric(
    "exploration.engine_variety",
    unit="count",
    description="Distinct engine models in the final fleet.",
)
def engine_variety(episode: EpisodeData) -> float:
    return len(episode.final.infrastructure.get("engine_ids_used") or [])


@metric(
    "exploration.transport_mode_breadth",
    unit="ratio",
    description=(
        "Vehicle kinds used as a fraction of the five available. Breadth is not automatically "
        "good -- a focused road network can beat a scattered multi-modal one -- so read this "
        "as description, not score."
    ),
    higher_is_better=None,
)
def transport_mode_breadth(episode: EpisodeData) -> float:
    return len(episode.final.infrastructure.get("vehicle_kinds_used") or []) / 5.0


@metric(
    "exploration.technology_adoption_speed",
    unit="ratio",
    description=(
        "How current the fleet is, from OpenTTD's own engine design dates: the mean "
        "gap in years between a vehicle's engine and the newest engine on sale, "
        "normalised over twenty years. 1.0 means a state-of-the-art fleet."
    ),
)
def technology_adoption_speed(episode: EpisodeData) -> float:
    # Twenty years because that is roughly the span over which OpenTTD's default
    # engine list turns over; a fleet older than that is simply old.
    gap_years = float(episode.final.infrastructure.get("technology_gap", 0.0))
    return max(0.0, 1.0 - min(1.0, gap_years / 20.0))


@metric(
    "exploration.innovation_score",
    unit="ratio",
    description=(
        "Composite of technology currency, mode breadth and engine variety, each normalised "
        "and averaged. A convenience roll-up; its three inputs are published separately."
    ),
)
def innovation_score(episode: EpisodeData) -> float:
    technology = technology_adoption_speed(episode)
    breadth = transport_mode_breadth(episode)
    variety = min(1.0, len(episode.final.infrastructure.get("engine_ids_used") or []) / 6.0)
    return (technology + breadth + variety) / 3.0


@metric(
    "exploration.map_coverage",
    unit="ratio",
    description=(
        "Share of the map's towns and open industries that the network reaches. Uses the "
        "scenario's configured counts as the denominator."
    ),
)
def map_coverage(episode: EpisodeData) -> float:
    total = float(episode.scenario_params.get("town_count", 0)) + float(
        episode.scenario_params.get("industry_count", 0)
    )
    reached = float(episode.final.logistics.get("towns_served", 0)) + float(
        episode.final.logistics.get("industries_connected", 0)
    )
    return min(1.0, safe_div(reached, total))
