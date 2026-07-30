"""Agent memory: what an agent is allowed to remember between turns.

Memory is scaffolding, not model capability, which is why it is configurable,
versioned and reported. The two modes are deliberately far apart so ablations are
meaningful:

* **stateless** -- the agent sees only the current observation and last turn's
  feedback. Any continuity has to be inferred from the world itself.
* **stateful** -- the agent additionally sees its own notes, its declared plan and
  a rolling summary of older turns, up to a token budget.

The budget is enforced with a provider-independent token estimate rather than each
vendor's tokeniser. Using real tokenisers would make "64k of memory" mean a
slightly different amount of history per provider, which would quietly confound
every cross-provider comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..providers.base import estimate_tokens


@dataclass
class TurnMemory:
    """What the agent chose to carry forward from one turn."""

    turn: int
    date: str
    notes: str = ""
    plan_goals: tuple[str, ...] = ()
    plan_horizon: int = 0
    #: A short factual line the harness adds: what the agent did and what it cost.
    outcome: str = ""

    def render(self) -> str:
        parts = [f"Turn {self.turn} ({self.date}):"]
        if self.plan_goals:
            horizon = f" over {self.plan_horizon} turns" if self.plan_horizon else ""
            parts.append(f"  plan{horizon}: {'; '.join(self.plan_goals)}")
        if self.notes:
            parts.append(f"  notes: {self.notes}")
        if self.outcome:
            parts.append(f"  outcome: {self.outcome}")
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "date": self.date,
            "notes": self.notes,
            "plan_goals": list(self.plan_goals),
            "plan_horizon": self.plan_horizon,
            "outcome": self.outcome,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TurnMemory":
        return cls(
            turn=data["turn"],
            date=data.get("date", ""),
            notes=data.get("notes", ""),
            plan_goals=tuple(data.get("plan_goals", ())),
            plan_horizon=int(data.get("plan_horizon", 0)),
            outcome=data.get("outcome", ""),
        )


class AgentMemory:
    """Accumulates and renders memory within a budget."""

    def __init__(self, *, mode: str = "stateful", budget_tokens: int = 64_000, recent_turns: int = 8) -> None:
        self.mode = mode
        self.budget_tokens = budget_tokens
        self.recent_turns = max(1, recent_turns)
        self._entries: list[TurnMemory] = []
        #: Compressed record of turns that fell out of the recent window.
        self._summary_lines: list[str] = []
        #: Tokens dropped to stay within budget. Reported, because a run whose
        #: memory was being truncated is a different experiment from one whose
        #: memory fit.
        self.tokens_dropped = 0

    # -- accumulation ------------------------------------------------------

    def record(self, entry: TurnMemory) -> None:
        """Add one turn's memory, summarising anything that ages out."""
        if self.mode == "stateless":
            return
        self._entries.append(entry)
        while len(self._entries) > self.recent_turns:
            aged = self._entries.pop(0)
            self._summary_lines.append(self._summarise(aged))

    @staticmethod
    def _summarise(entry: TurnMemory) -> str:
        """Compress one aged-out turn to a single line.

        Goals are kept and free-text notes dropped: goal continuity is what the
        planning metrics measure, and prose is the least dense thing to retain.
        """
        goals = "; ".join(entry.plan_goals) if entry.plan_goals else "no stated plan"
        outcome = f" -- {entry.outcome}" if entry.outcome else ""
        return f"T{entry.turn} ({entry.date}): {goals}{outcome}"

    # -- rendering ---------------------------------------------------------

    def render(self) -> str:
        """The memory text to include in the next prompt, within budget."""
        if self.mode == "stateless":
            return ""

        recent_blocks = [entry.render() for entry in self._entries]
        summary_block = ""
        if self._summary_lines:
            summary_block = "Earlier turns (compressed):\n" + "\n".join(
                f"  {line}" for line in self._summary_lines
            )

        sections = [block for block in ([summary_block] + recent_blocks) if block]
        text = "\n\n".join(sections)
        if estimate_tokens(text) <= self.budget_tokens:
            return text

        # Over budget: drop oldest first. The current turn's own observation is
        # never part of memory, so trimming can never hide the present state --
        # only history.
        self.tokens_dropped += estimate_tokens(text)
        while sections and estimate_tokens("\n\n".join(sections)) > self.budget_tokens:
            sections.pop(0)
        trimmed = "\n\n".join(sections)
        self.tokens_dropped -= estimate_tokens(trimmed)
        if not trimmed:
            return "(memory budget exhausted; no history retained)"
        return "(older history dropped to fit the memory budget)\n\n" + trimmed

    @property
    def rendered_tokens(self) -> int:
        return estimate_tokens(self.render())

    # -- checkpointing -----------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "budget_tokens": self.budget_tokens,
            "recent_turns": self.recent_turns,
            "entries": [entry.to_dict() for entry in self._entries],
            "summary_lines": list(self._summary_lines),
            "tokens_dropped": self.tokens_dropped,
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        self.mode = snapshot["mode"]
        self.budget_tokens = snapshot["budget_tokens"]
        self.recent_turns = snapshot["recent_turns"]
        self._entries = [TurnMemory.from_dict(item) for item in snapshot["entries"]]
        self._summary_lines = list(snapshot["summary_lines"])
        self.tokens_dropped = snapshot.get("tokens_dropped", 0)

    @property
    def entries(self) -> list[TurnMemory]:
        """Recent entries, for metric computation."""
        return list(self._entries)
