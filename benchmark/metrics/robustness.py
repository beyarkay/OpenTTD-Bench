"""Robustness metrics: behaviour after something goes wrong.

Each recovery metric follows the same shape: locate the adverse event, compare
performance in a window before it with a window after, and report the ratio. That
makes them comparable to each other, and makes the neutral value explicit --
``1.0`` means "no measurable effect", which is also what is returned when the
event never occurred, so absence of adversity is never mistaken for resilience.
"""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, mean, safe_div

#: Turns either side of an event used for the before/after comparison.
WINDOW = 6


def _recovery_ratio(episode: EpisodeData, event_type: str) -> float:
    """Mean profit after the first event of a type, over mean profit before it."""
    occurrences = episode.events_of_type(event_type)
    if not occurrences:
        return 1.0
    first_turn = occurrences[0][0]
    profits = episode.series("financial", "profit")
    index = max(0, min(len(profits) - 1, first_turn - 1))
    before = profits[max(0, index - WINDOW) : index]
    after = profits[index : index + WINDOW]
    if not before or not after:
        return 1.0
    before_mean = mean(before)
    after_mean = mean(after)
    if before_mean <= 0:
        # Nothing to recover to; report improvement in absolute terms instead of
        # a meaningless ratio.
        return 1.0 if after_mean >= before_mean else 0.0
    return after_mean / before_mean


@metric(
    "robustness.recovery_after_industry_closure",
    unit="ratio",
    description=(
        "Mean profit in the six turns after the first industry closure divided by the six "
        "before. 1.0 means unaffected, and is also returned when no closure occurred."
    ),
)
def recovery_after_industry_closure(episode: EpisodeData) -> float:
    return _recovery_ratio(episode, "industry_closed")


@metric(
    "robustness.recovery_after_competitor_expansion",
    unit="ratio",
    description="The same before/after profit ratio around the first competitor expansion.",
)
def recovery_after_competitor_expansion(episode: EpisodeData) -> float:
    return _recovery_ratio(episode, "competitor_expansion")


@metric(
    "robustness.recovery_after_breakdown",
    unit="ratio",
    description="The same before/after profit ratio around the first vehicle breakdown.",
)
def recovery_after_breakdown(episode: EpisodeData) -> float:
    return _recovery_ratio(episode, "vehicle_breakdown")


@metric(
    "robustness.recovery_after_recession",
    unit="ratio",
    description="The same before/after profit ratio around the start of the first recession.",
)
def recovery_after_recession(episode: EpisodeData) -> float:
    return _recovery_ratio(episode, "recession_start")


@metric(
    "robustness.survived",
    unit="boolean",
    description="1.0 when the episode reached its turn limit without bankruptcy.",
)
def survived(episode: EpisodeData) -> float:
    return 1.0 if episode.termination_reason == "turn_limit" else 0.0


@metric(
    "robustness.bankruptcy_recovery",
    unit="ratio",
    description=(
        "For episodes that begin insolvent (negative starting net worth), the fraction of "
        "the initial deficit that was closed. Returns 1.0 for episodes that did not start "
        "insolvent, so the metric never penalises a healthy scenario."
    ),
)
def bankruptcy_recovery(episode: EpisodeData) -> float:
    start_net = float(episode.initial_financial.get("net_worth", 0))
    if start_net >= 0:
        return 1.0
    end_net = float(episode.final.financial.get("net_worth", start_net))
    return max(0.0, min(2.0, (end_net - start_net) / abs(start_net)))


@metric(
    "robustness.adverse_event_count",
    unit="count",
    description="Total adverse world events experienced. Context for the recovery ratios.",
    higher_is_better=None,
)
def adverse_event_count(episode: EpisodeData) -> float:
    adverse = {"industry_closed", "vehicle_breakdown", "competitor_expansion", "recession_start"}
    return sum(1 for event in episode.all_events() if event.get("type") in adverse)


@metric(
    "robustness.served_industry_closures",
    unit="count",
    description=(
        "Industry closures that hit an industry the agent was serving -- the ones that "
        "actually destroyed value."
    ),
    higher_is_better=None,
)
def served_industry_closures(episode: EpisodeData) -> float:
    return sum(
        1
        for _, event in episode.events_of_type("industry_closed")
        if event.get("served")
    )


@metric(
    "robustness.worst_turn_drawdown",
    unit="GBP",
    description="Largest single-turn loss.",
    higher_is_better=False,
)
def worst_turn_drawdown(episode: EpisodeData) -> float:
    profits = episode.series("financial", "profit")
    if not profits:
        return 0.0
    return abs(min(min(profits), 0.0))


@metric(
    "robustness.cash_crisis_turns",
    unit="count",
    description=(
        "Turns spent with less than one turn of average costs in the bank -- time spent "
        "one bad month from insolvency."
    ),
    higher_is_better=False,
)
def cash_crisis_turns(episode: EpisodeData) -> float:
    costs = episode.series("financial", "costs")
    average = mean(costs)
    if average <= 0:
        return 0.0
    return sum(1 for cash in episode.series("financial", "cash") if cash < average)
