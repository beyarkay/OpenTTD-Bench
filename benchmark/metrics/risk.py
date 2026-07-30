"""Risk metrics: how much exposure the agent carried."""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, mean, safe_div, stdev


@metric(
    "risk.debt_ratio",
    unit="ratio",
    description="Final loan divided by final company value. Above 1.0 means debt exceeds assets.",
    higher_is_better=False,
)
def debt_ratio(episode: EpisodeData) -> float:
    financial = episode.final.financial
    value = float(financial.get("company_value", 0))
    if value <= 0:
        return 2.0 if float(financial.get("loan", 0)) > 0 else 0.0
    return float(financial.get("loan", 0)) / value


@metric(
    "risk.average_debt_ratio",
    unit="ratio",
    description="Mean per-turn debt-to-value ratio across the episode.",
    higher_is_better=False,
)
def average_debt_ratio(episode: EpisodeData) -> float:
    samples: list[float] = []
    for turn in episode.turns:
        value = float(turn.financial.get("company_value", 0))
        if value <= 0:
            continue
        samples.append(float(turn.financial.get("loan", 0)) / value)
    return mean(samples)


@metric(
    "risk.cash_reserves",
    unit="ratio",
    description="Mean cash as a fraction of mean company value: how much was kept liquid.",
    higher_is_better=None,
)
def cash_reserves(episode: EpisodeData) -> float:
    return safe_div(
        mean(episode.series("financial", "cash")), mean(episode.series("financial", "company_value"))
    )


@metric(
    "risk.expansion_aggressiveness",
    unit="ratio",
    description=(
        "Mean per-turn spend as a fraction of the cash available that turn. Values near 1.0 "
        "mean the agent habitually spent to the limit."
    ),
    higher_is_better=None,
)
def expansion_aggressiveness(episode: EpisodeData) -> float:
    samples: list[float] = []
    for turn in episode.turns:
        cash = float(turn.financial.get("cash", 0))
        spend = sum(float(record.get("cost", 0) or 0) for record in turn.accepted_actions)
        denominator = cash + spend
        if denominator <= 0:
            continue
        samples.append(min(1.0, max(0.0, spend / denominator)))
    return mean(samples)


@metric(
    "risk.safety_margin",
    unit="turns",
    description=(
        "Mean number of turns of average cost covered by cash on hand. A direct read on how "
        "close to the edge the company operated. Capped at 100."
    ),
)
def safety_margin(episode: EpisodeData) -> float:
    costs = mean(episode.series("financial", "costs"))
    if costs <= 0:
        return 100.0
    return min(100.0, mean(episode.series("financial", "cash")) / costs)


@metric(
    "risk.loan_utilisation",
    unit="ratio",
    description="Final loan as a fraction of the loan facility available.",
    higher_is_better=None,
)
def loan_utilisation(episode: EpisodeData) -> float:
    maximum = float(episode.scenario_params.get("max_loan", 0))
    return min(1.0, safe_div(float(episode.final.financial.get("loan", 0)), maximum))


@metric(
    "risk.revenue_concentration",
    unit="ratio",
    description=(
        "Share of all delivered units accounted for by the single largest cargo type. High "
        "values mean the company depends on one commodity, which the adverse scenarios punish."
    ),
    higher_is_better=False,
)
def revenue_concentration(episode: EpisodeData) -> float:
    delivered = episode.final.logistics.get("cargo_delivered") or {}
    amounts = [float(value) for value in delivered.values() if float(value) > 0]
    if not amounts:
        return 0.0
    return max(amounts) / sum(amounts)


@metric(
    "risk.cashflow_instability",
    unit="ratio",
    description=(
        "Standard deviation of per-turn profit divided by mean absolute per-turn profit -- a "
        "scale-free measure of how lumpy the earnings were."
    ),
    higher_is_better=False,
)
def cashflow_instability(episode: EpisodeData) -> float:
    profits = episode.series("financial", "profit")
    scale = mean([abs(value) for value in profits])
    return safe_div(stdev(profits), scale)
