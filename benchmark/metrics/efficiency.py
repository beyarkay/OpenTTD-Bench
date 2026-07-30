"""Efficiency metrics: output per unit of input."""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, safe_div


@metric(
    "efficiency.revenue_per_tile",
    unit="GBP/tile",
    description="Cumulative revenue divided by track tiles owned.",
)
def revenue_per_tile(episode: EpisodeData) -> float:
    infrastructure = episode.final.infrastructure
    tiles = float(infrastructure.get("rail_tiles", 0)) + float(infrastructure.get("road_tiles", 0))
    return safe_div(float(episode.final.financial.get("revenue_total", 0)), tiles)


@metric(
    "efficiency.revenue_per_vehicle",
    unit="GBP/vehicle",
    description="Cumulative revenue divided by fleet size.",
)
def revenue_per_vehicle(episode: EpisodeData) -> float:
    return safe_div(
        float(episode.final.financial.get("revenue_total", 0)),
        float(episode.final.logistics.get("vehicles", 0)),
    )


@metric(
    "efficiency.revenue_per_station",
    unit="GBP/station",
    description="Cumulative revenue divided by station count.",
)
def revenue_per_station(episode: EpisodeData) -> float:
    return safe_div(
        float(episode.final.financial.get("revenue_total", 0)),
        float(episode.final.infrastructure.get("stations", 0)),
    )


@metric(
    "efficiency.construction_efficiency",
    unit="GBP/GBP",
    description=(
        "Revenue earned per pound of construction spend. The clearest single measure of "
        "whether what was built was worth building."
    ),
)
def construction_efficiency(episode: EpisodeData) -> float:
    return safe_div(
        float(episode.final.financial.get("revenue_total", 0)),
        float(episode.final.infrastructure.get("infrastructure_cost", 0)),
    )


@metric(
    "efficiency.capital_efficiency",
    unit="GBP/GBP",
    description="Company value gained per pound of total spend.",
)
def capital_efficiency(episode: EpisodeData) -> float:
    gained = float(episode.final.company_value) - float(episode.start_company_value)
    return safe_div(gained, float(episode.final.financial.get("costs_total", 0)))


@metric(
    "efficiency.cargo_per_vehicle",
    unit="units/vehicle",
    description="Units delivered per vehicle in the final fleet.",
)
def cargo_per_vehicle(episode: EpisodeData) -> float:
    return safe_div(
        float(episode.final.logistics.get("units_delivered", 0)),
        float(episode.final.logistics.get("vehicles", 0)),
    )


@metric(
    "efficiency.vehicle_lifetime_utilisation",
    unit="ratio",
    description=(
        "Mean per-turn share of the fleet that was moving, averaged over the episode "
        "rather than sampled at the end -- so a fleet that sat idle for years and was "
        "fixed at the last moment does not score well."
    ),
)
def vehicle_lifetime_utilisation(episode: EpisodeData) -> float:
    samples: list[float] = []
    for turn in episode.turns:
        fleet = float(turn.logistics.get("vehicles", 0))
        if fleet <= 0:
            continue
        idle = float(turn.logistics.get("idle_vehicles", 0))
        samples.append(max(0.0, 1.0 - idle / fleet))
    return sum(samples) / len(samples) if samples else 0.0


@metric(
    "efficiency.maintenance_burden",
    unit="ratio",
    description="Final-turn maintenance and running costs as a share of final-turn revenue.",
    higher_is_better=False,
)
def maintenance_burden(episode: EpisodeData) -> float:
    financial = episode.final.financial
    overhead = float(financial.get("maintenance_this_turn", 0)) + float(
        financial.get("running_cost_this_turn", 0)
    )
    revenue = float(financial.get("revenue", 0))
    if revenue <= 0:
        return 1.0 if overhead > 0 else 0.0
    return overhead / revenue


@metric(
    "efficiency.revenue_per_action",
    unit="GBP/action",
    description=(
        "Cumulative revenue per accepted world-changing action -- a proxy for whether the "
        "agent's interventions were consequential."
    ),
)
def revenue_per_action(episode: EpisodeData) -> float:
    accepted = sum(len(turn.mutating_action_names) for turn in episode.turns)
    return safe_div(float(episode.final.financial.get("revenue_total", 0)), accepted)
