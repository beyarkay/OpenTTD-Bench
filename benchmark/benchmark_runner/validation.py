"""Two-stage action validation.

Every proposed action passes through two gates, and a rejection at either is
*recorded with an explanation and handed back to the agent*, never silently
dropped:

1. **schema** -- is this a well-formed action of a known type?
2. **environment** -- does OpenTTD accept it?

There was once a stage in between that re-checked an action against the
observation: does that station id exist, is the tile on the map, can that vehicle
kind call there. It is gone. Every such check is a second implementation of a rule
OpenTTD already owns, and it can disagree with the one that actually decides --
the checks written against the old reference simulator assumed its identifier
types and its depot semantics, and against real OpenTTD they rejected valid
actions and crashed on well-formed observations. OpenTTD's own refusals are
better feedback anyway: "tile (15, 40) is water; use BuildBridge to cross it" is
not something a pre-check would have synthesised.

Schema validation stays, because that is a statement about the protocol rather
than about the game: a malformed action has no meaning to send.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..core import schema as schema_mod
from ..env.actions import ACTIONS, ActionRecord, validate_action
from ..env.base import ActionOutcome

if TYPE_CHECKING:
    from ..env.openttd.adapter import OpenTTDEnvironment

#: Validation stage names, in order.
STAGES: tuple[str, ...] = ("schema", "environment", "accepted")


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating and (if valid) executing one action."""

    record: ActionRecord

    @property
    def accepted(self) -> bool:
        return self.record.accepted


class ActionValidator:
    """Validates and executes a turn's actions against an environment."""

    def __init__(self, *, max_actions_per_turn: int = 40) -> None:
        self.max_actions_per_turn = max_actions_per_turn

    def execute_turn(
        self, environment: "OpenTTDEnvironment", observation: dict[str, Any], actions: list[Any]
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
                        stage="schema",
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


def describe_record(record: ActionRecord) -> str:
    """One-line feedback string for a validated action, shown to the agent."""
    if record.accepted:
        created = ", ".join(f"{key}={value}" for key, value in sorted(record.created.items()))
        detail = f" ({created})" if created else ""
        cost = f" cost £{record.cost:,}" if record.cost else ""
        return f"{record.name} accepted{detail}{cost}."
    reason = "; ".join(record.errors) or "rejected"
    return f"{record.name} rejected at {record.stage} validation: {reason}"


__all__ = [
    "STAGES",
    "ActionValidator",
    "ValidationResult",
    "describe_record",
    "schema_mod",
    "ActionOutcome",
]
