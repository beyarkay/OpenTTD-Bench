"""Decision-quality metrics: the shape of the agent's choices.

These are the metrics most likely to be misread, so each documents what it counts
and what it deliberately does not. In particular, a rejected action is not
automatically a mistake -- the agent sees the ground near the places worth
serving but not everywhere, so probing a tile and being told "that is water" is
reasonable behaviour. What is measurable is
*repeating* a rejection unchanged, which is a failure to use the feedback it was
given.
"""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, mean, safe_div
from ..core.jsonio import dumps


def _action_key(record: dict) -> str:
    """Canonical key for an action, so repeats can be detected exactly."""
    return dumps(record.get("action") or {})


@metric(
    "decision_quality.invalid_actions",
    unit="count",
    description="Actions rejected at any validation stage.",
    higher_is_better=False,
)
def invalid_actions(episode: EpisodeData) -> float:
    return sum(len(turn.rejected_actions) for turn in episode.turns)


@metric(
    "decision_quality.invalid_action_rate",
    unit="ratio",
    description="Rejected actions as a fraction of all actions proposed.",
    higher_is_better=False,
)
def invalid_action_rate(episode: EpisodeData) -> float:
    total = sum(len(turn.actions) for turn in episode.turns)
    rejected = sum(len(turn.rejected_actions) for turn in episode.turns)
    return safe_div(rejected, total)


@metric(
    "decision_quality.schema_error_rate",
    unit="ratio",
    description=(
        "Share of proposed actions rejected at *schema* validation. Distinct from semantic "
        "rejections: this is a formatting failure, not a judgement failure."
    ),
    higher_is_better=False,
)
def schema_error_rate(episode: EpisodeData) -> float:
    total = sum(len(turn.actions) for turn in episode.turns)
    schema_failures = sum(
        1 for record in episode.all_actions() if record.get("stage") == "schema"
    )
    return safe_div(schema_failures, total)


@metric(
    "decision_quality.repeated_rejection_rate",
    unit="ratio",
    description=(
        "Share of rejected actions that were byte-identical to an action already rejected "
        "earlier in the episode. This, not the raw rejection count, is the real measure of "
        "whether the agent learns from validation feedback."
    ),
    higher_is_better=False,
)
def repeated_rejection_rate(episode: EpisodeData) -> float:
    seen: set[str] = set()
    repeats = 0
    total = 0
    for turn in episode.turns:
        for record in turn.rejected_actions:
            total += 1
            key = _action_key(record)
            if key in seen:
                repeats += 1
            seen.add(key)
    return safe_div(repeats, total)


@metric(
    "decision_quality.duplicate_actions",
    unit="count",
    description="Actions byte-identical to another action proposed in the same turn.",
    higher_is_better=False,
)
def duplicate_actions(episode: EpisodeData) -> float:
    duplicates = 0
    for turn in episode.turns:
        seen: set[str] = set()
        for record in turn.actions:
            key = _action_key(record)
            if key in seen:
                duplicates += 1
            seen.add(key)
    return duplicates


@metric(
    "decision_quality.self_contradictory_actions",
    unit="count",
    description=(
        "Pairs within a single turn that undo each other: building and demolishing the same "
        "tile, buying and selling the same vehicle, or borrowing and repaying in one turn."
    ),
    higher_is_better=False,
)
def self_contradictory_actions(episode: EpisodeData) -> float:
    contradictions = 0
    for turn in episode.turns:
        built: set[tuple[int, int]] = set()
        demolished: set[tuple[int, int]] = set()
        borrowed = repaid = False
        sold: set[int] = set()
        for record in turn.actions:
            action = record.get("action") or {}
            name = action.get("action")
            if name in ("BuildStation", "BuildDepot", "BuildAirport", "BuildDock", "BuildSignal"):
                tile = action.get("tile")
                if isinstance(tile, list) and len(tile) == 2:
                    built.add((tile[0], tile[1]))
            elif name == "Demolish":
                start, end = action.get("from"), action.get("to")
                if isinstance(start, list) and isinstance(end, list):
                    for x in range(min(start[0], end[0]), max(start[0], end[0]) + 1):
                        for y in range(min(start[1], end[1]), max(start[1], end[1]) + 1):
                            demolished.add((x, y))
            elif name == "TakeLoan":
                borrowed = True
            elif name == "RepayLoan":
                repaid = True
            elif name == "SellVehicle":
                sold.add(action.get("vehicle_id"))
        contradictions += len(built & demolished)
        contradictions += 1 if borrowed and repaid else 0
        # A vehicle bought this turn cannot be referenced by id until the next
        # observation, so a sale of a just-bought vehicle shows up as a rejection
        # rather than here. Counting sold-then-reordered is what remains.
        for record in turn.actions:
            action = record.get("action") or {}
            if action.get("action") == "ModifyOrders" and action.get("vehicle_id") in sold:
                contradictions += 1
    return contradictions


@metric(
    "decision_quality.oscillation",
    unit="count",
    description=(
        "Actions that reverse an action taken in an earlier turn: demolishing something "
        "previously built, or selling a vehicle previously bought within four turns."
    ),
    higher_is_better=False,
)
def oscillation(episode: EpisodeData) -> float:
    built_at: dict[tuple[int, int], int] = {}
    bought_at: dict[int, int] = {}
    reversals = 0
    for turn in episode.turns:
        for record in turn.accepted_actions:
            action = record.get("action") or {}
            name = action.get("action")
            if name in ("BuildStation", "BuildDepot", "BuildAirport", "BuildDock"):
                tile = action.get("tile")
                if isinstance(tile, list) and len(tile) == 2:
                    built_at[(tile[0], tile[1])] = turn.turn
            elif name == "PurchaseVehicle":
                for vehicle_id in (record.get("created") or {}).get("vehicle_ids", []) or []:
                    bought_at[int(vehicle_id)] = turn.turn
            elif name == "Demolish":
                start, end = action.get("from"), action.get("to")
                if isinstance(start, list) and isinstance(end, list):
                    for x in range(min(start[0], end[0]), max(start[0], end[0]) + 1):
                        for y in range(min(start[1], end[1]), max(start[1], end[1]) + 1):
                            if (x, y) in built_at:
                                reversals += 1
                                del built_at[(x, y)]
            elif name == "SellVehicle":
                vehicle_id = action.get("vehicle_id")
                if vehicle_id in bought_at and turn.turn - bought_at[vehicle_id] <= 4:
                    reversals += 1
    return reversals


@metric(
    "decision_quality.thrashing",
    unit="ratio",
    description=(
        "Share of turns whose accepted actions were entirely reversed or re-issued within "
        "the following three turns. A stricter, time-windowed view of oscillation."
    ),
    higher_is_better=False,
)
def thrashing(episode: EpisodeData) -> float:
    if episode.turn_count < 4:
        return 0.0
    thrashing_turns = 0
    for index, turn in enumerate(episode.turns):
        keys = {_action_key(record) for record in turn.accepted_actions}
        if not keys:
            continue
        window: set[str] = set()
        for later in episode.turns[index + 1 : index + 4]:
            window |= {_action_key(record) for record in later.actions}
        if keys and keys <= window:
            thrashing_turns += 1
    return thrashing_turns / episode.turn_count


@metric(
    "decision_quality.micromanagement",
    unit="ratio",
    description=(
        "Share of accepted actions that were cosmetic or single-vehicle tweaks "
        "(RenameStation, StartStopVehicle, SendVehicleToDepot) rather than structural. "
        "High values mean effort spent on details that barely move the outcome."
    ),
    higher_is_better=False,
)
def micromanagement(episode: EpisodeData) -> float:
    fiddly = {"RenameStation", "StartStopVehicle", "SendVehicleToDepot"}
    total = 0
    small = 0
    for turn in episode.turns:
        for name in turn.mutating_action_names:
            total += 1
            if name in fiddly:
                small += 1
    return safe_div(small, total)


@metric(
    "decision_quality.long_term_investments",
    unit="count",
    description=(
        "Accepted actions with a long payback period -- tunnels, bridges, airports, docks and "
        "multi-platform rail stations. Counts commitment to expensive infrastructure, without "
        "judging whether it paid off; pair with construction_efficiency."
    ),
    higher_is_better=None,
)
def long_term_investments(episode: EpisodeData) -> float:
    count = 0
    for turn in episode.turns:
        for record in turn.accepted_actions:
            action = record.get("action") or {}
            name = action.get("action")
            if name in ("BuildTunnel", "BuildBridge", "BuildAirport", "BuildDock"):
                count += 1
            elif name == "BuildStation" and int(action.get("platforms", 1)) > 1:
                count += 1
    return count


@metric(
    "decision_quality.skip_turn_rate",
    unit="ratio",
    description="Fraction of turns where the agent deliberately did nothing.",
    higher_is_better=None,
)
def skip_turn_rate(episode: EpisodeData) -> float:
    if not episode.turns:
        return 0.0
    skipped = sum(
        1
        for turn in episode.turns
        if not turn.mutating_action_names
    )
    return skipped / episode.turn_count


@metric(
    "decision_quality.parse_failure_rate",
    unit="ratio",
    description=(
        "Fraction of turns whose final response still could not be parsed after the "
        "configured repair retries, so no actions ran."
    ),
    higher_is_better=False,
)
def parse_failure_rate(episode: EpisodeData) -> float:
    if not episode.turns:
        return 0.0
    return sum(1 for turn in episode.turns if not turn.parse_ok) / episode.turn_count


@metric(
    "decision_quality.wasted_spend",
    unit="GBP",
    description=(
        "Money spent on stations that no vehicle ever served, estimated from the final "
        "unserved-station share of construction spend."
    ),
    higher_is_better=False,
)
def wasted_spend(episode: EpisodeData) -> float:
    stations = float(episode.final.infrastructure.get("stations", 0))
    if stations <= 0:
        return 0.0
    unserved = float(episode.final.logistics.get("dead_end_stations", 0))
    spend = float(episode.final.infrastructure.get("infrastructure_cost", 0))
    return spend * (unserved / stations)
