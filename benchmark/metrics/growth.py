"""Growth metrics.

Growth is measured against the scenario's own starting position, so a scenario
that begins with an inherited profitable network is not credited for value it was
given.
"""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, mean, safe_div


@metric(
    "growth.value_growth",
    unit="GBP",
    description="Company value gained over the starting value.",
)
def value_growth(episode: EpisodeData) -> float:
    return float(episode.final.company_value) - float(episode.start_company_value)


@metric(
    "growth.growth_rate",
    unit="ratio",
    description=(
        "Final company value divided by starting company value, minus one. Zero when "
        "the starting value was not positive."
    ),
)
def growth_rate(episode: EpisodeData) -> float:
    start = float(episode.start_company_value)
    if start <= 0:
        return 0.0
    return float(episode.final.company_value) / start - 1.0


@metric(
    "growth.compound_annual_growth",
    unit="ratio/year",
    description=(
        "Compound annual growth rate of company value over the in-game years elapsed. "
        "Zero when the starting or final value is not positive."
    ),
)
def compound_annual_growth(episode: EpisodeData) -> float:
    start = float(episode.start_company_value)
    end = float(episode.final.company_value)
    if start <= 0 or end <= 0:
        return 0.0
    return (end / start) ** (1.0 / episode.years_elapsed) - 1.0


@metric(
    "growth.expansion_rate",
    unit="stations/year",
    description="Stations built per in-game year.",
    higher_is_better=None,
)
def expansion_rate(episode: EpisodeData) -> float:
    return safe_div(float(episode.final.infrastructure.get("stations", 0)), episode.years_elapsed)


@metric(
    "growth.fleet_growth_rate",
    unit="vehicles/year",
    description="Vehicles acquired per in-game year.",
    higher_is_better=None,
)
def fleet_growth_rate(episode: EpisodeData) -> float:
    return safe_div(float(episode.final.logistics.get("vehicles", 0)), episode.years_elapsed)


@metric(
    "growth.years_profitable",
    unit="years",
    description="In-game years whose summed per-turn profit was positive.",
)
def years_profitable(episode: EpisodeData) -> float:
    by_year: dict[int, float] = {}
    for turn in episode.turns:
        by_year[turn.year] = by_year.get(turn.year, 0.0) + float(turn.profit)
    return sum(1 for total in by_year.values() if total > 0)


@metric(
    "growth.time_to_first_profit",
    unit="turns",
    description=(
        "Turns until the first profitable turn. Returns the episode length when the "
        "company never turned a profit, so later is always worse."
    ),
    higher_is_better=False,
)
def time_to_first_profit(episode: EpisodeData) -> float:
    for turn in episode.turns:
        if turn.profit > 0:
            return float(turn.turn)
    return float(episode.turn_count or 1)


@metric(
    "growth.time_to_first_delivery",
    unit="turns",
    description=(
        "Turns until the first cargo was delivered. Measures how quickly an agent gets "
        "a working route running rather than planning."
    ),
    higher_is_better=False,
)
def time_to_first_delivery(episode: EpisodeData) -> float:
    for turn in episode.turns:
        if float(turn.logistics.get("units_delivered", 0)) > 0:
            return float(turn.turn)
    return float(episode.turn_count or 1)


@metric(
    "growth.time_to_sustained_profitability",
    unit="turns",
    description=(
        "Turns until the start of the first run of four consecutive profitable turns. "
        "Returns the episode length when no such run occurred."
    ),
    higher_is_better=False,
)
def time_to_sustained_profitability(episode: EpisodeData) -> float:
    run = 0
    for turn in episode.turns:
        if turn.profit > 0:
            run += 1
            if run >= 4:
                return float(turn.turn - 3)
        else:
            run = 0
    return float(episode.turn_count or 1)


@metric(
    "growth.late_stage_momentum",
    unit="ratio",
    description=(
        "Mean profit over the final quarter of the episode divided by mean profit over "
        "the first quarter. Above one means the company was still accelerating."
    ),
)
def late_stage_momentum(episode: EpisodeData) -> float:
    profits = episode.series("financial", "profit")
    if len(profits) < 8:
        return 0.0
    quarter = max(1, len(profits) // 4)
    early = mean(profits[:quarter])
    late = mean(profits[-quarter:])
    if early <= 0:
        # An unprofitable start that ends profitable is unambiguous improvement;
        # a ratio is undefined, so report the late figure scaled into a
        # comparable range rather than a divide-by-zero.
        return 2.0 if late > 0 else 0.0
    return late / early
