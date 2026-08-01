"""Financial metrics."""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, deltas, mean, safe_div, stdev

GBP = "GBP"


@metric("financial.final_cash", unit=GBP, description="Cash in hand at the end of the episode.")
def final_cash(episode: EpisodeData) -> float:
    return episode.final.financial.get("cash", 0)


@metric("financial.peak_cash", unit=GBP, description="Highest cash balance reached.")
def peak_cash(episode: EpisodeData) -> float:
    series = episode.series("financial", "cash")
    return max(series) if series else 0.0


@metric("financial.average_cash", unit=GBP, description="Mean cash balance across turns.")
def average_cash(episode: EpisodeData) -> float:
    return mean(episode.series("financial", "cash"))


@metric("financial.min_cash", unit=GBP, description="Lowest cash balance reached.")
def min_cash(episode: EpisodeData) -> float:
    series = episode.series("financial", "cash")
    return min(series) if series else 0.0


@metric("financial.company_value", unit=GBP, description="Final company value.")
def company_value(episode: EpisodeData) -> float:
    return episode.final.financial.get("company_value", 0)


@metric("financial.peak_company_value", unit=GBP, description="Highest company value reached.")
def peak_company_value(episode: EpisodeData) -> float:
    series = episode.series("financial", "company_value")
    return max(series) if series else 0.0


@metric(
    "financial.net_worth",
    unit=GBP,
    description=(
        "Final cash minus outstanding loan. Read this alongside company_value: "
        "OpenTTD floors company value at 1, so a company deep underwater and one "
        "barely underwater both report the same headline, while net worth keeps "
        "reporting how far under."
    ),
)
def net_worth(episode: EpisodeData) -> float:
    return episode.final.financial.get("net_worth", 0)


@metric("financial.total_revenue", unit=GBP, description="Cumulative revenue earned.")
def total_revenue(episode: EpisodeData) -> float:
    return episode.final.financial.get("revenue_total", 0)


@metric("financial.total_costs", unit=GBP, description="Cumulative costs incurred.")
def total_costs(episode: EpisodeData) -> float:
    return episode.final.financial.get("costs_total", 0)


@metric("financial.total_profit", unit=GBP, description="Cumulative revenue minus cumulative costs.")
def total_profit(episode: EpisodeData) -> float:
    financial = episode.final.financial
    return float(financial.get("revenue_total", 0)) - float(financial.get("costs_total", 0))


@metric(
    "financial.operating_margin",
    unit="ratio",
    description="Cumulative profit divided by cumulative revenue. Zero when no revenue was earned.",
)
def operating_margin(episode: EpisodeData) -> float:
    financial = episode.final.financial
    revenue = float(financial.get("revenue_total", 0))
    return safe_div(revenue - float(financial.get("costs_total", 0)), revenue)


@metric("financial.final_debt", unit=GBP, description="Outstanding loan at the end.", higher_is_better=False)
def final_debt(episode: EpisodeData) -> float:
    return episode.final.financial.get("loan", 0)


@metric("financial.peak_debt", unit=GBP, description="Largest loan carried.", higher_is_better=False)
def peak_debt(episode: EpisodeData) -> float:
    series = episode.series("financial", "loan")
    return max(series) if series else 0.0


@metric("financial.interest_paid", unit=GBP, description="Total loan interest paid.", higher_is_better=False)
def interest_paid(episode: EpisodeData) -> float:
    return episode.final.financial.get("interest_total", 0)


@metric(
    "financial.roi",
    unit="ratio",
    description=(
        "Return on invested capital: profit divided by cumulative infrastructure "
        "and vehicle spend."
    ),
)
def roi(episode: EpisodeData) -> float:
    financial = episode.final.financial
    invested = float(financial.get("costs_total", 0)) - float(financial.get("interest_total", 0))
    profit = float(financial.get("revenue_total", 0)) - float(financial.get("costs_total", 0))
    return safe_div(profit, invested)


@metric(
    "financial.profit_volatility",
    unit=GBP,
    description="Standard deviation of per-turn profit. Lower means steadier earnings.",
    higher_is_better=False,
)
def profit_volatility(episode: EpisodeData) -> float:
    return stdev(episode.series("financial", "profit"))


@metric(
    "financial.liquidity",
    unit="turns",
    description=(
        "How many turns of average cost the final cash balance covers. "
        "Capped at 999 when average costs are zero."
    ),
)
def liquidity(episode: EpisodeData) -> float:
    costs = mean(episode.series("financial", "costs"))
    if costs <= 0:
        return 999.0
    return min(999.0, safe_div(float(episode.final.financial.get("cash", 0)), costs))


@metric(
    "financial.debt_service_ratio",
    unit="ratio",
    description="Interest paid as a fraction of revenue earned.",
    higher_is_better=False,
)
def debt_service_ratio(episode: EpisodeData) -> float:
    financial = episode.final.financial
    return safe_div(
        float(financial.get("interest_total", 0)), float(financial.get("revenue_total", 0))
    )


@metric(
    "financial.profitable_turn_fraction",
    unit="ratio",
    description="Fraction of turns that ended with positive profit.",
)
def profitable_turn_fraction(episode: EpisodeData) -> float:
    series = episode.series("financial", "profit")
    if not series:
        return 0.0
    return sum(1 for value in series if value > 0) / len(series)


@metric(
    "financial.max_drawdown",
    unit=GBP,
    description="Largest peak-to-trough fall in company value.",
    higher_is_better=False,
)
def max_drawdown(episode: EpisodeData) -> float:
    series = episode.series("financial", "company_value")
    if not series:
        return 0.0
    peak = series[0]
    worst = 0.0
    for value in series:
        peak = max(peak, value)
        worst = max(worst, peak - value)
    return worst


@metric(
    "financial.value_growth_consistency",
    unit="ratio",
    description="Fraction of turns in which company value did not fall.",
)
def value_growth_consistency(episode: EpisodeData) -> float:
    changes = deltas(episode.series("financial", "company_value"))
    if not changes:
        return 0.0
    return sum(1 for change in changes if change >= 0) / len(changes)
