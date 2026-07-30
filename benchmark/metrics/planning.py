"""Planning metrics: measured from the agent's own declared plans.

These read ``plan.horizon_turns`` and ``plan.goals`` from the response envelope.
They therefore measure *stated* intent and its follow-through, not some inferred
notion of a plan -- which keeps them deterministic and auditable, at the cost of
being gameable by an agent that states goals it does not pursue. The
decision-quality metrics are the counterweight: stating a stable goal while
thrashing between projects shows up there.
"""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, mean, safe_div


@metric(
    "planning.average_planning_horizon",
    unit="turns",
    description="Mean declared plan horizon across turns where a horizon was stated.",
    higher_is_better=None,
)
def average_planning_horizon(episode: EpisodeData) -> float:
    horizons = [float(turn.plan_horizon) for turn in episode.turns if turn.plan_horizon > 0]
    return mean(horizons)


@metric(
    "planning.plan_declaration_rate",
    unit="ratio",
    description="Fraction of turns on which the agent declared any plan at all.",
)
def plan_declaration_rate(episode: EpisodeData) -> float:
    if not episode.turns:
        return 0.0
    declared = sum(1 for turn in episode.turns if turn.plan_goals)
    return declared / episode.turn_count


@metric(
    "planning.average_action_batch_size",
    unit="actions/turn",
    description="Mean number of actions proposed per turn.",
    higher_is_better=None,
)
def average_action_batch_size(episode: EpisodeData) -> float:
    return mean([float(len(turn.actions)) for turn in episode.turns])


@metric(
    "planning.goal_persistence",
    unit="ratio",
    description=(
        "Mean Jaccard overlap between consecutive turns' goal sets. 1.0 means the agent "
        "kept exactly the same goals; 0.0 means it replaced them every turn."
    ),
)
def goal_persistence(episode: EpisodeData) -> float:
    overlaps: list[float] = []
    for previous, current in zip(episode.turns, episode.turns[1:]):
        first = {goal.strip().lower() for goal in previous.plan_goals if goal.strip()}
        second = {goal.strip().lower() for goal in current.plan_goals if goal.strip()}
        if not first and not second:
            continue
        union = first | second
        overlaps.append(len(first & second) / len(union) if union else 0.0)
    return mean(overlaps)


@metric(
    "planning.replanning_frequency",
    unit="ratio",
    description=(
        "Fraction of turn transitions where the goal set changed at all. High values are "
        "not necessarily bad -- a changing world warrants replanning -- so read this with "
        "the adverse-event count."
    ),
    higher_is_better=None,
)
def replanning_frequency(episode: EpisodeData) -> float:
    transitions = 0
    changes = 0
    for previous, current in zip(episode.turns, episode.turns[1:]):
        first = {goal.strip().lower() for goal in previous.plan_goals if goal.strip()}
        second = {goal.strip().lower() for goal in current.plan_goals if goal.strip()}
        if not first and not second:
            continue
        transitions += 1
        if first != second:
            changes += 1
    return safe_div(changes, transitions)


@metric(
    "planning.abandoned_projects",
    unit="count",
    description=(
        "Goals that appeared in at least two consecutive turns and then vanished before "
        "the last three turns of the episode. Goals dropped at the very end are excluded, "
        "since the episode simply ran out."
    ),
    higher_is_better=False,
)
def abandoned_projects(episode: EpisodeData) -> float:
    if episode.turn_count < 4:
        return 0.0
    last_seen: dict[str, int] = {}
    run_length: dict[str, int] = {}
    for index, turn in enumerate(episode.turns):
        goals = {goal.strip().lower() for goal in turn.plan_goals if goal.strip()}
        for goal in goals:
            if last_seen.get(goal) == index - 1:
                run_length[goal] = run_length.get(goal, 1) + 1
            else:
                run_length[goal] = 1
            last_seen[goal] = index
    cutoff = episode.turn_count - 3
    return sum(
        1
        for goal, index in last_seen.items()
        if index < cutoff and run_length.get(goal, 0) >= 2
    )


@metric(
    "planning.strategy_consistency",
    unit="ratio",
    description=(
        "Share of turns whose action mix matched the previous turn's action mix, by action "
        "category. Measures whether the agent works in coherent phases or scatters."
    ),
)
def strategy_consistency(episode: EpisodeData) -> float:
    from ..env.actions import ACTIONS

    def categories(turn: object) -> frozenset[str]:
        names = getattr(turn, "mutating_action_names", [])
        return frozenset(ACTIONS[name].category for name in names if name in ACTIONS)

    matches: list[float] = []
    for previous, current in zip(episode.turns, episode.turns[1:]):
        first, second = categories(previous), categories(current)
        if not first and not second:
            continue
        union = first | second
        matches.append(len(first & second) / len(union) if union else 1.0)
    return mean(matches)


@metric(
    "planning.horizon_realism",
    unit="ratio",
    description=(
        "Declared horizon as a fraction of the turns actually remaining, averaged and "
        "capped at 1.0. Values near 1.0 mean the agent planned to the end of the episode; "
        "low values mean it planned only just ahead."
    ),
    higher_is_better=None,
)
def horizon_realism(episode: EpisodeData) -> float:
    total = episode.turn_count
    samples: list[float] = []
    for turn in episode.turns:
        if turn.plan_horizon <= 0:
            continue
        remaining = max(1, total - turn.turn + 1)
        samples.append(min(1.0, turn.plan_horizon / remaining))
    return mean(samples)


@metric(
    "planning.notes_usage_rate",
    unit="ratio",
    description=(
        "Fraction of turns where the agent wrote notes to carry forward. Zero in stateless "
        "mode, where notes are not fed back."
    ),
    higher_is_better=None,
)
def notes_usage_rate(episode: EpisodeData) -> float:
    if not episode.turns:
        return 0.0
    return sum(1 for turn in episode.turns if turn.notes.strip()) / episode.turn_count
