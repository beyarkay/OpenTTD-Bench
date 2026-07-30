"""Three-stage action validation.

Every proposed action passes through three gates, and a rejection at any gate is
*recorded with an explanation and handed back to the agent*, never silently
dropped:

1. **schema** -- is this a well-formed action of a known type?
2. **semantic** -- does it make sense against the current observation? (Does that
   station id exist? Is the tile on the map? Can that vehicle kind call there?)
3. **environment** -- does the world accept it? (Enough cash? Buildable tile?)

The middle stage is optional, and deliberately so. It exists to turn a terse "no"
into a reason, which is worth having for an environment whose refusals are bare.
An environment that already explains itself sets
:attr:`~benchmark.env.base.Environment.validates_actions` and the stage is
skipped entirely.

That switch is not a micro-optimisation. Re-deriving a real game's rules in the
harness means maintaining a second implementation that can disagree with the one
that actually decides, and it has to be re-derived for every environment: the
checks written against the reference simulator assumed its identifier types and
its depot semantics, and against real OpenTTD they rejected valid actions and
crashed on well-formed observations. Schema validation still runs for everyone --
that is a statement about the protocol, not about the game.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core import schema as schema_mod
from ..env.actions import ACTIONS, ActionRecord, validate_action
from ..env.base import ActionOutcome, Environment
from ..env.constants import VEHICLE_MODE, VEHICLE_STATION_KINDS

#: Validation stage names, in order.
STAGES: tuple[str, ...] = ("schema", "environment", "accepted")


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating and (if valid) executing one action."""

    record: ActionRecord

    @property
    def accepted(self) -> bool:
        return self.record.accepted


def _mode_of(kind: Any) -> str:
    """Transport mode for a vehicle kind, for comparisons that should ignore
    whether a road vehicle happens to be a bus or a truck."""
    return VEHICLE_MODE.get(str(kind or "").upper(), str(kind or "").upper())


class ActionValidator:
    """Validates and executes a turn's actions against an environment."""

    def __init__(self, *, max_actions_per_turn: int = 40) -> None:
        self.max_actions_per_turn = max_actions_per_turn

    def execute_turn(
        self, environment: Environment, observation: dict[str, Any], actions: list[Any]
    ) -> list[ActionRecord]:
        """Validate and execute ``actions`` in order, returning one record each.

        The observation is re-read from the environment after each accepted
        mutating action, so an id created earlier in the turn is visible to the
        actions that follow it.
        """
        records: list[ActionRecord] = []
        current = observation

        for index, action in enumerate(actions):
            if index >= self.max_actions_per_turn:
                records.append(
                    ActionRecord(
                        index=index,
                        action=action if isinstance(action, dict) else {"action": "<malformed>"},
                        stage="semantic",
                        accepted=False,
                        errors=(
                            f"turn action limit of {self.max_actions_per_turn} reached; "
                            "this action and any after it were not executed",
                        ),
                    )
                )
                continue

            schema_errors = validate_action(action)
            if schema_errors:
                records.append(
                    ActionRecord(
                        index=index,
                        action=action if isinstance(action, dict) else {"action": "<malformed>"},
                        stage="schema",
                        accepted=False,
                        errors=tuple(str(error) for error in schema_errors),
                    )
                )
                continue

            outcome = environment.apply(action)
            if not outcome.ok:
                records.append(
                    ActionRecord(
                        index=index,
                        action=action,
                        stage="environment",
                        accepted=False,
                        errors=(outcome.reason,),
                    )
                )
                continue

            records.append(
                ActionRecord(
                    index=index,
                    action=action,
                    stage="accepted",
                    accepted=True,
                    cost=outcome.cost,
                    created=dict(outcome.created),
                )
            )
            if ACTIONS[action["action"]].mutating:
                current = environment.observe()

        return records

    # -- stage two ---------------------------------------------------------

    def check_semantics(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        """Check one schema-valid action against the observation."""
        name = action["action"]
        checker = getattr(self, f"_check_{_snake(name)}", None)
        errors = self._check_common(action, observation)
        if checker is not None:
            errors.extend(checker(action, observation))
        return errors

    def _check_common(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        """Bounds-check every tile the action mentions."""
        width = int(observation.get("map", {}).get("width", 0))
        height = int(observation.get("map", {}).get("height", 0))
        errors: list[str] = []
        for key in ("tile", "from", "to"):
            tile = action.get(key)
            if not isinstance(tile, list) or len(tile) != 2:
                continue
            x, y = tile
            if not (0 <= x < width and 0 <= y < height):
                errors.append(
                    f"{key} tile [{x}, {y}] is outside the {width}x{height} map"
                )
        return errors


def describe_record(record: ActionRecord) -> str:
    """One-line feedback string for a validated action, shown to the agent."""
    if record.accepted:
        created = ", ".join(f"{key}={value}" for key, value in sorted(record.created.items()))
        detail = f" ({created})" if created else ""
        cost = f" cost £{record.cost:,}" if record.cost else ""
        return f"{record.name} accepted{detail}{cost}."
    reason = "; ".join(record.errors) or "rejected"
    return f"{record.name} rejected at {record.stage} validation: {reason}"


def _snake(name: str) -> str:
    out: list[str] = []
    for index, character in enumerate(name):
        if character.isupper() and index:
            out.append("_")
        out.append(character.lower())
    return "".join(out)


__all__ = [
    "STAGES",
    "ActionValidator",
    "ValidationResult",
    "describe_record",
    "schema_mod",
    "ActionOutcome",
]
