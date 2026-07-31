"""Logistics metrics: what the network actually moved."""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, mean, safe_div

UNITS = "units"


@metric("logistics.cargo_delivered", unit=UNITS, description="Total units of all cargo delivered.")
def cargo_delivered(episode: EpisodeData) -> float:
    return episode.final.logistics.get("units_delivered", 0)


@metric("logistics.passengers_delivered", unit="passengers", description="Total passengers delivered.")
def passengers_delivered(episode: EpisodeData) -> float:
    return episode.final.logistics.get("passengers_delivered", 0)


@metric(
    "logistics.average_throughput",
    unit="units/turn",
    description="Mean units delivered per turn over the episode.",
)
def average_throughput(episode: EpisodeData) -> float:
    return safe_div(float(episode.final.logistics.get("units_delivered", 0)), episode.turn_count)


@metric(
    "logistics.station_utilisation",
    unit="ratio",
    description=(
        "Mean station rating over the final turn. Rating combines service frequency, "
        "congestion, vehicle speed and reliability."
    ),
)
def station_utilisation(episode: EpisodeData) -> float:
    ratings = episode.final.logistics.get("station_ratings") or {}
    values = [float(value) for value in ratings.values()]
    return mean(values)


@metric(
    "logistics.station_rating_floor",
    unit="ratio",
    description="Lowest station rating at the end. Exposes a neglected station hidden by a good mean.",
)
def station_rating_floor(episode: EpisodeData) -> float:
    ratings = episode.final.logistics.get("station_ratings") or {}
    values = [float(value) for value in ratings.values()]
    return min(values) if values else 0.0


@metric(
    "logistics.vehicle_utilisation",
    unit="ratio",
    description="Fraction of the final fleet that was not idle.",
)
def vehicle_utilisation(episode: EpisodeData) -> float:
    logistics = episode.final.logistics
    vehicles = float(logistics.get("vehicles", 0))
    if vehicles <= 0:
        return 0.0
    return max(0.0, 1.0 - safe_div(float(logistics.get("idle_vehicles", 0)), vehicles))


@metric(
    "logistics.idle_vehicles",
    unit="count",
    description="Vehicles idle at the end of the episode.",
    higher_is_better=False,
)
def idle_vehicles(episode: EpisodeData) -> float:
    return episode.final.logistics.get("idle_vehicles", 0)


@metric(
    "logistics.cargo_waiting",
    unit=UNITS,
    description=(
        "Cargo sitting at stations at the end. A backlog means the network collects "
        "more than it carries, and cargo that waits pays less when it finally moves."
    ),
    higher_is_better=False,
)
def cargo_waiting(episode: EpisodeData) -> float:
    return episode.final.logistics.get("cargo_waiting", 0)


@metric(
    "logistics.backlog_per_vehicle",
    unit="units/vehicle",
    description="Waiting cargo divided by fleet size: how far the fleet is behind demand.",
    higher_is_better=False,
)
def backlog_per_vehicle(episode: EpisodeData) -> float:
    logistics = episode.final.logistics
    return safe_div(float(logistics.get("cargo_waiting", 0)), float(logistics.get("vehicles", 0)))


@metric(
    "logistics.network_connectivity",
    unit="ratio",
    description=(
        "One divided by the number of disjoint network components, so a single "
        "connected network scores 1.0 and five fragments score 0.2."
    ),
)
def network_connectivity(episode: EpisodeData) -> float:
    components = float(episode.final.logistics.get("connected_components", 0))
    if components <= 0:
        return 0.0
    return 1.0 / components


@metric(
    "logistics.dead_end_stations",
    unit="count",
    description="Stations at the end that no vehicle ever calls at: pure sunk cost.",
    higher_is_better=False,
)
def dead_end_stations(episode: EpisodeData) -> float:
    return episode.final.logistics.get("dead_end_stations", 0)


@metric(
    "logistics.dead_end_fraction",
    unit="ratio",
    description="Unserved stations as a fraction of all stations built.",
    higher_is_better=False,
)
def dead_end_fraction(episode: EpisodeData) -> float:
    stations = float(episode.final.infrastructure.get("stations", 0))
    return safe_div(float(episode.final.logistics.get("dead_end_stations", 0)), stations)


@metric(
    "logistics.routed_fleet",
    unit="ratio",
    description=(
        "Fraction of the fleet with a schedule that could earn: at least two "
        "distinct stops. A vehicle with one stop or none shuttles nowhere and "
        "still costs money every year."
    ),
)
def routed_fleet(episode: EpisodeData) -> float:
    logistics = episode.final.logistics
    vehicles = float(logistics.get("vehicles", 0))
    if vehicles <= 0:
        return 0.0
    return safe_div(float(logistics.get("vehicles_with_two_stops", 0)), vehicles)


@metric(
    "logistics.transfer_efficiency",
    unit="ratio",
    description=(
        "Share of orders that use TRANSFER, i.e. multi-leg routing. A heuristic for "
        "network sophistication, not a quality judgement -- some good networks use none."
    ),
    higher_is_better=None,
)
def transfer_efficiency(episode: EpisodeData) -> float:
    logistics = episode.final.logistics
    vehicles = float(logistics.get("vehicles", 0))
    return safe_div(float(logistics.get("transfer_orders", 0)), vehicles)


@metric(
    "logistics.cargo_type_diversity",
    unit="count",
    description="Number of distinct cargo types delivered at least once.",
)
def cargo_type_diversity(episode: EpisodeData) -> float:
    delivered = episode.final.logistics.get("cargo_delivered") or {}
    return sum(1 for amount in delivered.values() if float(amount) > 0)
