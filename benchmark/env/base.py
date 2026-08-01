"""The values an environment hands back to the harness.

There is one environment -- :class:`~benchmark.env.openttd.adapter.OpenTTDEnvironment`
-- and these are the types it speaks in. They live apart from the adapter only
because the runner, the validator and the metric layer all need them, and none of
those should have to import the game to name an action's verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.jsonio import canonicalise


@dataclass(frozen=True)
class ActionOutcome:
    """The environment's verdict on one attempted action.

    ``ok`` False is a normal, recorded benchmark event -- an agent proposing an
    impossible build is a measurement, not a harness error. ``reason`` must be
    specific enough to hand back to the agent as feedback.
    """

    ok: bool
    reason: str = ""
    #: Money actually spent (negative for income), in whole pounds.
    cost: int = 0
    #: Environment-assigned identifiers created by this action, e.g.
    #: ``{"station_id": 4}``. Lets the agent refer to what it just built.
    created: dict[str, Any] = field(default_factory=dict)
    #: Free-form structured detail for the log; never shown to the agent.
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return canonicalise(
            {
                "ok": self.ok,
                "reason": self.reason,
                "cost": self.cost,
                "created": self.created,
                "detail": self.detail,
            }
        )

    @classmethod
    def accepted(cls, *, cost: int = 0, **created: Any) -> "ActionOutcome":
        return cls(ok=True, cost=cost, created=created)

    @classmethod
    def rejected(cls, reason: str, **detail: Any) -> "ActionOutcome":
        return cls(ok=False, reason=reason, detail=detail)


@dataclass(frozen=True)
class TurnReport:
    """What happened while simulated time advanced by one turn."""

    #: Human-readable world events (industry closed, vehicle crashed, ...). These
    #: are shown to the agent so it can react, and drive robustness metrics.
    events: list[str] = field(default_factory=list)
    #: Machine-readable event records for metric computation.
    event_records: list[dict[str, Any]] = field(default_factory=list)
    #: True once the scenario's terminal condition is reached.
    done: bool = False
    #: Why the episode ended, when ``done``.
    termination_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return canonicalise(
            {
                "events": self.events,
                "event_records": self.event_records,
                "done": self.done,
                "termination_reason": self.termination_reason,
            }
        )


class EnvironmentError_(RuntimeError):
    """Raised when the environment itself fails, as opposed to an action failing.

    Named with a trailing underscore to avoid shadowing the builtin.
    """
