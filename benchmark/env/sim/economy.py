"""The reference simulator's economy: prices, payments, ratings and valuation.

These formulas are the benchmark's economic ground truth, so they are written
out explicitly here rather than scattered through the adapter. They are shaped
after OpenTTD's behaviour -- longer hauls pay more, slow delivery pays less,
badly served stations stop generating cargo -- without copying its constants.

Every function is pure and deterministic. Money is always whole pounds; floats
are used inside a calculation and truncated once at the end, so rounding can
never drift between platforms.
"""

from __future__ import annotations

from ..constants import CARGO_PAYMENT

# -- construction prices ---------------------------------------------------

#: Cost per tile of plain track/road on flat land, before terrain multipliers.
RAIL_COST_PER_TILE = 950
ROAD_COST_PER_TILE = 420

#: Station costs by kind. Rail stations additionally pay per platform-tile.
STATION_BASE_COST: dict[str, int] = {
    "RAIL": 5600,
    "BUS": 2400,
    "TRUCK": 2600,
    "AIRPORT": 42000,
    "DOCK": 18000,
}
RAIL_STATION_COST_PER_TILE = 1450

#: Airport size multipliers on :data:`STATION_BASE_COST` and capacity.
AIRPORT_SIZES: dict[str, dict[str, float]] = {
    "SMALL": {"cost": 1.0, "capacity": 1.0, "catchment": 5},
    "LARGE": {"cost": 2.4, "capacity": 2.0, "catchment": 7},
    "INTERNATIONAL": {"cost": 5.1, "capacity": 3.4, "catchment": 9},
}

DEPOT_COST: dict[str, int] = {
    "TRAIN": 7800,
    "BUS": 3100,
    "TRUCK": 3300,
    "AIRCRAFT": 26000,
    "SHIP": 14500,
}

BRIDGE_COST_PER_TILE = 6400
TUNNEL_COST_PER_TILE = 9200
SIGNAL_COST = 620
TERRAFORM_COST_PER_TILE = 1750
DEMOLISH_COST_PER_TILE = 210

#: Annual maintenance, charged pro-rata per turn.
RAIL_MAINTENANCE_PER_TILE_YEAR = 78
ROAD_MAINTENANCE_PER_TILE_YEAR = 34
STATION_MAINTENANCE_PER_YEAR: dict[str, int] = {
    "RAIL": 1450,
    "BUS": 480,
    "TRUCK": 520,
    "AIRPORT": 7200,
    "DOCK": 2600,
}

#: Annual loan interest rate.
LOAN_INTEREST_RATE = 0.031

#: Catchment radius by station kind. Rail stations gain radius with size.
CATCHMENT_RADIUS: dict[str, int] = {
    "RAIL": 4,
    "BUS": 3,
    "TRUCK": 3,
    "AIRPORT": 5,
    "DOCK": 5,
}

#: How much cargo a station can hold before it stops accepting more.
STATION_CAPACITY_PER_UNIT: dict[str, int] = {
    "RAIL": 700,
    "BUS": 300,
    "TRUCK": 320,
    "AIRPORT": 900,
    "DOCK": 800,
}

#: Tiles a vehicle covers per day at 1 km/h. Calibrated so a 56 km/h truck
#: covers about 25 tiles in a 30-day turn -- roughly one leg of a typical short
#: route per turn -- and a 120 km/h train crosses about 54. That gives
#: cross-map routes a multi-turn latency for long-horizon planning to bite on,
#: while keeping local routes responsive enough to iterate.
TILES_PER_DAY_PER_KMH = 0.0149

#: Global multiplier on :data:`benchmark.env.constants.CARGO_PAYMENT` base rates.
#: Documented as one constant rather than baked into eleven base rates so the
#: calibration is auditable in one place.
#:
#: Calibrated against a reference route: two truck stations, a depot, 25 tiles of
#: road and four early trucks costs about £54,000 to build and £7,100 a year to
#: run, and moves roughly 480 units a year. At this scale that route earns about
#: £33,000 a year -- comfortably profitable, paying back in under two years -- while
#: an unconnected, congested or under-served version of the same route still loses
#: money. That gap is what lets skill separate: the benchmark would measure nothing
#: if competent play were merely break-even.
PAYMENT_SCALE = 3.0

#: Haul length at which the distance factor equals 1.0, and the exponent applied
#: to the ratio. Sub-linear, so doubling haul length pays less than double --
#: which keeps absurd cross-map routes from dominating short dense networks.
PAYMENT_REFERENCE_DISTANCE = 20.0
PAYMENT_DISTANCE_EXPONENT = 0.75

#: Fraction of purchase price a vehicle retains, per year of age.
VEHICLE_DEPRECIATION_PER_YEAR = 0.11
VEHICLE_MIN_RESALE_FRACTION = 0.18

#: Reliability lost per year of age, and the floor it decays to.
RELIABILITY_DECAY_PER_YEAR = 0.055
RELIABILITY_FLOOR = 0.25

#: Fraction of infrastructure spend counted towards company value.
INFRASTRUCTURE_VALUE_FRACTION = 0.55


def rail_cost(tiles: int, terrain_multiplier_sum: float) -> int:
    """Cost of laying ``tiles`` of track whose terrain multipliers sum to the given value."""
    return int(RAIL_COST_PER_TILE * terrain_multiplier_sum) if tiles else 0


def road_cost(tiles: int, terrain_multiplier_sum: float) -> int:
    return int(ROAD_COST_PER_TILE * terrain_multiplier_sum) if tiles else 0


def station_cost(kind: str, *, platforms: int = 1, length: int = 1, size: str | None = None) -> int:
    """Cost of a station, including per-tile cost for rail and size for airports."""
    base = STATION_BASE_COST[kind]
    if kind == "RAIL":
        return base + RAIL_STATION_COST_PER_TILE * platforms * length
    if kind == "AIRPORT" and size:
        return int(base * AIRPORT_SIZES[size]["cost"])
    return base


def station_capacity(kind: str, *, platforms: int = 1, length: int = 1, size: str | None = None) -> int:
    """How much cargo of each type a station will hold before refusing more."""
    base = STATION_CAPACITY_PER_UNIT[kind]
    if kind == "RAIL":
        return base * max(1, platforms)
    if kind == "AIRPORT" and size:
        return int(base * AIRPORT_SIZES[size]["capacity"])
    return base


def catchment_radius(kind: str, *, platforms: int = 1, length: int = 1, size: str | None = None) -> int:
    if kind == "RAIL":
        return CATCHMENT_RADIUS["RAIL"] + max(platforms, length) // 3
    if kind == "AIRPORT" and size:
        return int(AIRPORT_SIZES[size]["catchment"])
    return CATCHMENT_RADIUS[kind]


def cargo_payment(cargo: str, units: int, distance: int, transit_days: float, station_rating: float) -> int:
    """Revenue for delivering ``units`` of ``cargo`` over ``distance`` tiles.

    Three effects compose:

    * **distance** -- pay rises with haul length, sub-linearly, normalised so a
      :data:`PAYMENT_REFERENCE_DISTANCE`-tile haul earns the cargo's base rate;
    * **transit time** -- beyond a cargo-specific grace period, pay decays
      exponentially, so perishables punish slow routes harder than coal does;
    * **destination rating** -- a poorly served destination pays less, which
      couples revenue to network quality rather than raw vehicle count.
    """
    if units <= 0:
        return 0
    base_rate, grace_days, decay = CARGO_PAYMENT[cargo]

    distance_factor = (
        max(1, distance) / PAYMENT_REFERENCE_DISTANCE
    ) ** PAYMENT_DISTANCE_EXPONENT

    overdue = max(0.0, transit_days - grace_days)
    # Exponential decay, floored so a very slow delivery still pays something
    # rather than becoming free cargo disposal.
    time_factor = max(0.12, (1.0 - decay) ** overdue) if decay < 1 else 0.12

    rating_factor = 0.55 + 0.45 * max(0.0, min(1.0, station_rating))

    return int(PAYMENT_SCALE * base_rate * units * distance_factor * time_factor * rating_factor)


def station_rating(
    *,
    waiting: int,
    capacity: int,
    turns_since_service: int,
    best_vehicle_speed: int,
    vehicle_reliability: float,
) -> float:
    """Rate a station in ``0..1``.

    Ratings drive both revenue and how much cargo a town or industry bothers to
    deliver, so a neglected station degrades in a self-reinforcing way -- the
    behaviour that makes "build then abandon" strategies measurably bad.
    """
    if turns_since_service >= 6:
        return 0.05

    # Freshness: serviced this turn is perfect, decaying over five turns.
    freshness = max(0.0, 1.0 - turns_since_service / 6.0)

    # Congestion: a station stuffed to capacity is being served too slowly.
    fill = 0.0 if capacity <= 0 else min(1.0, waiting / capacity)
    congestion = 1.0 - fill**1.5

    # Faster, more reliable vehicles rate better.
    speed_factor = min(1.0, best_vehicle_speed / 140.0) if best_vehicle_speed else 0.0
    reliability_factor = max(0.0, min(1.0, vehicle_reliability))

    rating = 0.42 * freshness + 0.28 * congestion + 0.16 * speed_factor + 0.14 * reliability_factor
    return max(0.0, min(1.0, rating))


def vehicle_resale_value(purchase_cost: int, age_years: float) -> int:
    """What a vehicle sells for after ``age_years``."""
    retained = max(VEHICLE_MIN_RESALE_FRACTION, 1.0 - VEHICLE_DEPRECIATION_PER_YEAR * age_years)
    return int(purchase_cost * retained)


def vehicle_reliability(base_reliability: float, age_years: float) -> float:
    """Reliability after ``age_years`` without servicing."""
    return max(RELIABILITY_FLOOR, base_reliability - RELIABILITY_DECAY_PER_YEAR * age_years)


def tiles_per_turn(speed_kmh: int, days_per_turn: int, reliability: float) -> float:
    """How far a vehicle travels in one turn.

    Unreliable vehicles effectively move slower, standing in for the time lost
    to breakdowns without needing a separate per-day breakdown simulation.
    """
    effective_speed = speed_kmh * (0.65 + 0.35 * max(0.0, min(1.0, reliability)))
    return effective_speed * TILES_PER_DAY_PER_KMH * days_per_turn


def loan_interest(loan: int, days: int) -> int:
    """Interest charged on ``loan`` over ``days``."""
    if loan <= 0:
        return 0
    return int(loan * LOAN_INTEREST_RATE * days / 365.0)


def infrastructure_value(total_infrastructure_spend: int) -> int:
    """The share of cumulative construction spend that counts as company value.

    Infrastructure is not fully liquid: a network is worth less than it cost, but
    more than nothing. The fraction is deliberately explicit and documented so
    company-value comparisons across models are interpretable.
    """
    return int(total_infrastructure_spend * INFRASTRUCTURE_VALUE_FRACTION)
