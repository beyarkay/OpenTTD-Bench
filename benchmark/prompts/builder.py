"""Turns an observation into provider-ready messages.

Prompts are a *versioned artefact*, not incidental formatting. Two runs with
different prompts are not comparable, so the template family (``v1``) and a hash
of the exact template bytes both go into the run manifest, and every rendered
prompt is written to ``prompt.txt`` per turn.

Templates live in ``benchmark/prompts/<version>/`` as Markdown. Substitution is
plain :meth:`str.format` rather than a template engine: no dependency, and the
output is a pure function of the template bytes plus the inputs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.jsonio import dumps
from ..env.actions import ACTIONS, ACTIONS_BY_CATEGORY
from ..providers.base import Message

PROMPTS_ROOT = Path(__file__).resolve().parent


class PromptVersionError(ValueError):
    """Raised when a requested prompt version does not exist."""


@dataclass(frozen=True)
class TurnFeedback:
    """What happened last turn, fed back so the agent can adapt.

    Without this an agent repeats the same rejected action forever, and the
    "invalid actions" metric would measure the harness's silence rather than the
    model's judgement.
    """

    #: One line per action: what it was and what became of it.
    action_results: tuple[str, ...] = ()
    #: World events from the environment (industry closed, vehicle broke down).
    events: tuple[str, ...] = ()
    #: Set when the response could not be parsed at all.
    parse_error: str = ""

    @property
    def is_empty(self) -> bool:
        return not (self.action_results or self.events or self.parse_error)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_results": list(self.action_results),
            "events": list(self.events),
            "parse_error": self.parse_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TurnFeedback":
        return cls(
            action_results=tuple(data.get("action_results") or ()),
            events=tuple(data.get("events") or ()),
            parse_error=str(data.get("parse_error", "")),
        )


@dataclass(frozen=True)
class RenderedPrompt:
    """A prompt ready to send, plus what it cost to build."""

    messages: tuple[Message, ...]
    system_text: str
    turn_text: str
    #: Hash of the template bytes used, for the manifest.
    template_digest: str

    def as_text(self) -> str:
        """The whole prompt as one string, for ``prompt.txt``."""
        return "\n\n".join(
            f"=== {message.role} ===\n{message.content}" for message in self.messages
        )


class PromptBuilder:
    """Renders prompts for one prompt version."""

    def __init__(self, version: str = "v1") -> None:
        self.version = version
        directory = PROMPTS_ROOT / version
        if not directory.is_dir():
            available = sorted(p.name for p in PROMPTS_ROOT.iterdir() if p.is_dir() and p.name != "__pycache__")
            raise PromptVersionError(
                f"unknown prompt version {version!r}; available: {', '.join(available)}"
            )
        self._system_template = (directory / "system.md").read_text(encoding="utf-8")
        self._turn_template = (directory / "turn.md").read_text(encoding="utf-8")
        self._digest = hashlib.blake2b(
            (self._system_template + "\x00" + self._turn_template).encode("utf-8"),
            digest_size=16,
        ).hexdigest()

    @property
    def template_digest(self) -> str:
        return self._digest

    def build(
        self,
        observation: dict[str, Any],
        *,
        total_turns: int,
        goal: str,
        feedback: TurnFeedback | None = None,
        memory_text: str = "",
    ) -> RenderedPrompt:
        """Render the system and user messages for one turn."""
        system_text = self._system_template.format(
            total_turns=total_turns,
            days_per_turn=observation.get("days_per_turn", 30),
            goal=goal or "Grow the company as much as possible.",
            action_reference=self._action_reference(),
        )
        turn_text = self._turn_template.format(
            turn=observation.get("turn", 0) + 1,
            total_turns=total_turns,
            date=observation.get("date", "?"),
            turns_remaining=observation.get("turns_remaining", 0),
            memory_block=self._memory_block(memory_text),
            feedback_block=self._feedback_block(feedback),
            state_json=dumps(observation, indent=2),
        )
        return RenderedPrompt(
            messages=(Message("system", system_text), Message("user", turn_text)),
            system_text=system_text,
            turn_text=turn_text,
            template_digest=self._digest,
        )

    # -- sections ----------------------------------------------------------

    @staticmethod
    def _action_reference() -> str:
        """Compact per-action reference, grouped by category.

        Generated from :data:`benchmark.env.actions.ACTIONS` rather than written
        by hand, so the prompt cannot drift out of sync with what the validator
        accepts -- which would make invalid-action counts meaningless.
        """
        lines: list[str] = []
        for category in sorted(ACTIONS_BY_CATEGORY):
            lines.append(f"### {category}")
            for name in ACTIONS_BY_CATEGORY[category]:
                spec = ACTIONS[name]
                schema = spec.schema
                required = [field for field in schema["required"] if field != "action"]
                optional = [
                    field
                    for field in sorted(schema["properties"])
                    if field != "action" and field not in required
                ]
                signature = ", ".join(
                    [f"{field}" for field in required] + [f"{field}?" for field in optional]
                )
                lines.append(f"- `{name}({signature})` -- {spec.summary}")
            lines.append("")
        lines.append(
            "Tiles are `[x, y]`. Orders are "
            "`{\"station_id\": int, \"flags\": [...], \"cargo\": [...]}`; flags are "
            "LOAD_ANY, LOAD_FULL, UNLOAD_ALL, TRANSFER, NO_LOAD, NO_UNLOAD."
        )
        return "\n".join(lines)

    @staticmethod
    def _memory_block(memory_text: str) -> str:
        if not memory_text.strip():
            return ""
        return f"\nYour notes and history from earlier turns:\n\n{memory_text.strip()}\n"

    @staticmethod
    def _feedback_block(feedback: TurnFeedback | None) -> str:
        if feedback is None or feedback.is_empty:
            return ""
        lines = ["\nSince your last turn:"]
        if feedback.parse_error:
            lines.append(
                f"- Your previous reply could not be parsed and no actions ran: "
                f"{feedback.parse_error}"
            )
        for result in feedback.action_results:
            lines.append(f"- {result}")
        for event in feedback.events:
            lines.append(f"- {event}")
        return "\n".join(lines) + "\n"
