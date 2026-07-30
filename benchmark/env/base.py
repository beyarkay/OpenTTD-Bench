"""The environment adapter contract.

This is the seam that makes the benchmark generalise. Everything above it -- the
runner, providers, prompts, validation, logging, replay, metrics, reporting --
depends only on this interface. Swapping OpenTTD for OpenRCT2, Simutrans or a
bespoke simulator means writing one new :class:`Environment` subclass.

The contract is deliberately narrow:

* :meth:`Environment.reset` puts the world into a scenario's documented starting
  state and returns the first observation.
* :meth:`Environment.observe` returns the current structured observation.
* :meth:`Environment.apply` executes one already-schema-valid action and reports
  whether the environment accepted it.
* :meth:`Environment.advance` runs simulated time forward by one turn.
* :meth:`Environment.snapshot` / :meth:`Environment.restore` checkpoint the whole
  world, which is what makes interrupted runs resumable without replaying the
  model.

Observations are plain JSON-safe dicts, never objects: the agent sees exactly
what is written to ``state.json``, so a recorded run can be re-prompted without
the environment present.
"""

from __future__ import annotations

import abc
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


class Environment(abc.ABC):
    """Base class for every environment adapter."""

    #: Stable identifier used in configs and run manifests, e.g. ``"sim"``.
    name: str = "abstract"

    # -- lifecycle --------------------------------------------------------

    @abc.abstractmethod
    def reset(self, scenario: Any, seed: int) -> dict[str, Any]:
        """Initialise from ``scenario`` and ``seed``; return the first observation."""

    @abc.abstractmethod
    def observe(self) -> dict[str, Any]:
        """Return the current observation as a JSON-safe dict."""

    @abc.abstractmethod
    def apply(self, action: dict[str, Any]) -> ActionOutcome:
        """Execute one action that has already passed schema validation."""

    @abc.abstractmethod
    def advance(self) -> TurnReport:
        """Advance simulated time by exactly one turn."""

    def close(self) -> None:
        """Release resources. Safe to call more than once."""

    # -- determinism / resume --------------------------------------------

    #: Whether this environment rejects invalid actions with an explanation good
    #: enough to hand back to the agent unaided.
    #:
    #: When true the harness skips its *semantic* pre-checks and lets the
    #: environment be the authority. Those pre-checks exist only to turn a terse
    #: "no" into a reason, and re-deriving a real game's rules in Python to do it
    #: is both a large amount of duplicated logic and a reliable source of bugs:
    #: every semantic check is a second implementation that can disagree with the
    #: one that actually decides. Schema validation still runs -- that is about
    #: the protocol, not the game.
    validates_actions: bool = False

    #: Whether :meth:`snapshot` and :meth:`restore` actually work. An environment
    #: that cannot checkpoint is still perfectly usable -- it simply cannot be
    #: resumed -- and saying so here lets the runner skip checkpointing instead of
    #: failing every episode on its first turn.
    supports_checkpointing: bool = True

    @abc.abstractmethod
    def snapshot(self) -> dict[str, Any]:
        """Return a complete, JSON-serialisable checkpoint of world state.

        The returned value must be independent of the environment's internals:
        advancing the world afterwards must not change it. A snapshot that
        aliased live state would look correct in the common case -- the runner
        serialises it immediately -- and silently corrupt any caller that held
        one across a turn.
        """

    @abc.abstractmethod
    def restore(self, snapshot: dict[str, Any]) -> None:
        """Restore world state from :meth:`snapshot` output.

        ``restore(snapshot())`` must be an exact round trip: an episode resumed
        from a checkpoint has to produce the same bytes as one that ran straight
        through, or resume would silently break determinism.
        """

    @abc.abstractmethod
    def version_info(self) -> dict[str, str]:
        """Versions this adapter pins, merged into the run manifest."""

    # -- introspection ----------------------------------------------------

    @property
    @abc.abstractmethod
    def turn_index(self) -> int:
        """Number of completed turns."""

    @property
    @abc.abstractmethod
    def game_date(self) -> str:
        """Current in-game date as ``YYYY-MM-DD``."""

    def state_digest(self) -> str:
        """A hash of the observable world, used to assert determinism in tests."""
        import hashlib

        from ..core.jsonio import dumps

        return hashlib.blake2b(dumps(self.snapshot()).encode("utf-8"), digest_size=16).hexdigest()
