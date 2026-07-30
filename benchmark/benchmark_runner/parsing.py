"""Extracting a structured response from model text.

Models wrap JSON in prose, in Markdown fences, or emit it with a trailing comma.
None of that is interesting to measure, so the parser is deliberately tolerant
about *packaging* while being strict about *content*: the envelope must validate
against :data:`benchmark.env.actions.RESPONSE_SCHEMA`, and individual actions are
validated separately by the three-stage validator.

The line matters. Being lenient about a missing closing brace measures formatting
luck; being lenient about what an action means would measure the harness's
guesswork. So there is no natural-language interpretation here at all -- an
unparseable response produces a recorded parse failure and a repair retry, not a
guessed action.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..core import schema as schema_mod
from ..env.actions import RESPONSE_SCHEMA

#: Fenced code block, optionally tagged as json.
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class ParsedResponse:
    """A model response after parsing."""

    ok: bool
    thoughts: str = ""
    notes: str = ""
    plan_goals: tuple[str, ...] = ()
    plan_horizon: int = 0
    actions: tuple[Any, ...] = ()
    error: str = ""
    #: How the JSON was located, for diagnosing formatting behaviour.
    extraction: str = ""
    raw_object: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "thoughts": self.thoughts,
            "notes": self.notes,
            "plan_goals": list(self.plan_goals),
            "plan_horizon": self.plan_horizon,
            "actions": list(self.actions),
            "error": self.error,
            "extraction": self.extraction,
        }


def parse_response(text: str) -> ParsedResponse:
    """Parse a model response into actions, or explain why it could not be."""
    if not text or not text.strip():
        return ParsedResponse(ok=False, error="the response was empty")

    candidate, extraction = _locate_json(text)
    if candidate is None:
        return ParsedResponse(
            ok=False,
            error=(
                "no JSON object found in the response; reply with a single JSON object "
                'like {"actions": [...]}'
            ),
            extraction="none",
        )

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as error:
        repaired = _repair(candidate)
        if repaired is None:
            return ParsedResponse(
                ok=False,
                error=f"the JSON object could not be parsed: {error.msg} at position {error.pos}",
                extraction=extraction,
            )
        parsed = repaired
        extraction += "+repaired"

    # A bare list of actions is unambiguous, so wrap it rather than dropping the
    # turn -- but only when every element really is an action, since guessing at
    # a list of something else would be interpretation.
    if isinstance(parsed, list) and parsed and all(_is_action_object(item) for item in parsed):
        parsed = {"actions": parsed}
        extraction += "+wrapped-list"

    if not isinstance(parsed, dict):
        return ParsedResponse(
            ok=False,
            error=f"expected a JSON object, got {type(parsed).__name__}",
            extraction=extraction,
        )

    # A bare action list is a common and unambiguous shape; accept it rather than
    # failing a turn over the wrapper.
    if "actions" not in parsed and _looks_like_action(parsed):
        parsed = {"actions": [parsed]}
        extraction += "+wrapped"

    errors = schema_mod.validate(parsed, RESPONSE_SCHEMA)
    if errors:
        return ParsedResponse(
            ok=False,
            error="; ".join(str(error) for error in errors[:6]),
            extraction=extraction,
            raw_object=parsed,
        )

    plan = parsed.get("plan") or {}
    return ParsedResponse(
        ok=True,
        thoughts=str(parsed.get("thoughts") or ""),
        notes=str(parsed.get("notes") or ""),
        plan_goals=tuple(str(goal) for goal in (plan.get("goals") or [])),
        plan_horizon=int(plan.get("horizon_turns") or 0),
        actions=tuple(parsed.get("actions") or ()),
        extraction=extraction,
        raw_object=parsed,
    )


#: Opening delimiters the scanner will start from, with their closers.
_CLOSERS = {"{": "}", "[": "]"}


def _locate_json(text: str) -> tuple[str | None, str]:
    """Find the JSON value in ``text``, reporting how it was found.

    Arrays are located as well as objects. That is not leniency for its own sake:
    a model that replies with a bare list of actions would otherwise have all but
    the first silently dropped by a scan that stops at the first closing brace,
    and quietly executing a subset of what the agent asked for is worse than
    either accepting the list or rejecting the reply.
    """
    stripped = text.strip()

    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped, "direct"
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped, "direct"

    for block in _FENCE.findall(text):
        block = block.strip()
        if block[:1] in _CLOSERS:
            return block, "fenced"

    # Fall back to delimiter matching from the first '{' or '[', which handles
    # prose on either side. String-aware so a brace inside a string cannot end
    # the scan.
    candidates = [index for index in (text.find("{"), text.find("[")) if index != -1]
    if not candidates:
        return None, "none"
    start = min(candidates)
    opener = text[start]
    closer = _CLOSERS[opener]
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        character = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == opener:
            depth += 1
        elif character == closer:
            depth -= 1
            if depth == 0:
                return text[start : index + 1], "scanned"
    return None, "unbalanced"


def _repair(candidate: str) -> dict[str, Any] | list[Any] | None:
    """Try a small set of safe, structure-only fixes.

    Only removes trailing commas and closes unterminated brackets. Nothing here
    can change the *meaning* of a value -- the goal is to survive a formatting
    slip, not to reconstruct intent.
    """
    attempt = re.sub(r",\s*([}\]])", r"\1", candidate)
    for _ in range(6):
        try:
            parsed = json.loads(attempt)
        except json.JSONDecodeError:
            opens = attempt.count("{") - attempt.count("}")
            brackets = attempt.count("[") - attempt.count("]")
            if opens <= 0 and brackets <= 0:
                return None
            attempt += "]" * max(0, brackets) + "}" * max(0, opens)
            continue
        return parsed if isinstance(parsed, (dict, list)) else None
    return None


def _looks_like_action(value: dict[str, Any]) -> bool:
    return isinstance(value.get("action"), str)


def _is_action_object(value: Any) -> bool:
    return isinstance(value, dict) and _looks_like_action(value)


def repair_instruction(error: str) -> str:
    """The follow-up message sent when a response could not be parsed.

    Kept blunt and mechanical on purpose: it must not hint at *what* to do in the
    game, only at how to format the reply. Otherwise the retry path would be
    smuggling strategy advice into the benchmark.
    """
    return (
        "Your previous reply could not be parsed and no actions were executed.\n"
        f"Problem: {error}\n\n"
        "Reply again with a single JSON object and nothing else -- no Markdown fences, "
        'no commentary. The shape is {"thoughts": "...", "plan": {"horizon_turns": N, '
        '"goals": ["..."]}, "notes": "...", "actions": [{"action": "...", ...}]}. '
        "Only 'actions' is required."
    )
