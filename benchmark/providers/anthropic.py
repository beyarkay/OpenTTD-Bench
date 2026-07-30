"""Anthropic Messages API adapter.

Notes that matter for the benchmark's determinism claims:

* Current frontier Anthropic models **reject** ``temperature``, ``top_p`` and
  ``top_k`` outright, and reject the old fixed ``budget_tokens`` thinking budget.
  Depth is controlled by ``output_config.effort`` instead. So "pin the
  temperature" is not a universal reproducibility lever, and this adapter refuses
  a run that asks for one rather than dropping it silently.
* Thinking is *always on* for the Fable/Mythos family; it cannot be disabled.
* Raw reasoning is never returned. With ``display: "summarized"`` a summary comes
  back; reasoning tokens are billed either way. Capability flags record this so
  the "reasoning tokens" metric is interpreted correctly.
"""

from __future__ import annotations

from typing import Any, Iterator

from .base import (
    Completion,
    InferenceParams,
    Message,
    Provider,
    ProviderCapabilities,
    ProviderRequestError,
    Usage,
    UnsupportedParameterError,
    estimate_tokens,
)
from .http import post_json, require_env
from .pricing import price_for, pricing_metadata

DEFAULT_BASE_URL = "https://api.anthropic.com"
API_VERSION = "2023-06-01"

#: Effort level for each of the benchmark's thinking budgets.
_EFFORT_BY_BUDGET: dict[str, str] = {
    "none": "low",
    "short": "low",
    "medium": "medium",
    "long": "high",
    "unlimited": "max",
}

#: Model-name fragments whose families reject sampling parameters and the
#: fixed-token thinking budget.
_NO_SAMPLING_FRAGMENTS: tuple[str, ...] = (
    "claude-fable",
    "claude-mythos",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-sonnet-5",
)

#: Families where thinking cannot be switched off at all.
_ALWAYS_THINKING_FRAGMENTS: tuple[str, ...] = ("claude-fable", "claude-mythos")

#: Families that accept ``output_config.effort``.
_EFFORT_FRAGMENTS: tuple[str, ...] = (
    "claude-fable",
    "claude-mythos",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-opus-4-5",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
)


class AnthropicProvider(Provider):
    """Talks to ``POST /v1/messages``."""

    name = "anthropic"

    def __init__(self, model: str = "claude-opus-5", **options: Any) -> None:
        super().__init__(model, **options)
        self.base_url = str(options.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        self.api_version = str(options.get("api_version") or API_VERSION)
        self.timeout = float(options.get("timeout", 600.0))
        self.max_attempts = int(options.get("max_attempts", 4))
        self._api_key_env = str(options.get("api_key_env") or "ANTHROPIC_API_KEY")
        self._api_key: str | None = None

    # -- capabilities ------------------------------------------------------

    def _matches(self, fragments: tuple[str, ...]) -> bool:
        lowered = self.model.lower()
        return any(fragment in lowered for fragment in fragments)

    def capabilities(self) -> ProviderCapabilities:
        modern = self._matches(_NO_SAMPLING_FRAGMENTS)
        return ProviderCapabilities(
            supports_temperature=not modern,
            supports_top_p=not modern,
            supports_seed=False,
            # Structured outputs exist, but the benchmark's response schema uses
            # length and item constraints the JSON-schema mode does not accept.
            # The prompt instructs JSON and the parser is tolerant, which is
            # needed for provider-independence anyway.
            supports_json_mode=False,
            supports_thinking=self._matches(_EFFORT_FRAGMENTS),
            supports_streaming=True,
            reasoning_opaque=True,
        )

    def validate_params(self, params: InferenceParams) -> None:
        super().validate_params(params)
        if params.thinking == "none" and self._matches(_ALWAYS_THINKING_FRAGMENTS):
            raise UnsupportedParameterError(
                f"model {self.model!r} always reasons and cannot run with thinking "
                "'none'; choose 'short' or higher"
            )

    # -- request construction ----------------------------------------------

    def _headers(self) -> dict[str, str]:
        if self._api_key is None:
            self._api_key = require_env(self._api_key_env, provider=self.name)
        return {
            "x-api-key": self._api_key,
            "anthropic-version": self.api_version,
        }

    def _build_payload(self, messages: list[Message], params: InferenceParams) -> dict[str, Any]:
        system_parts = [m.content for m in messages if m.role == "system"]
        turns = [m.to_dict() for m in messages if m.role != "system"]
        if not turns:
            raise ProviderRequestError("Anthropic requires at least one non-system message")

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": params.max_output_tokens,
            "messages": turns,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        caps = self.capabilities()
        if params.temperature is not None and caps.supports_temperature:
            payload["temperature"] = params.temperature
        if params.top_p is not None and caps.supports_top_p:
            payload["top_p"] = params.top_p
        if params.stop:
            payload["stop_sequences"] = list(params.stop)

        if caps.supports_thinking:
            if params.thinking == "none" and not self._matches(_ALWAYS_THINKING_FRAGMENTS):
                payload["thinking"] = {"type": "disabled"}
            else:
                # A summary is requested so the recorded trace shows *something*
                # about the reasoning; the raw chain of thought is never returned.
                payload["thinking"] = {"type": "adaptive", "display": "summarized"}
            payload["output_config"] = {"effort": _EFFORT_BY_BUDGET[params.thinking]}

        return payload

    # -- generation --------------------------------------------------------

    def generate(self, messages: list[Message], params: InferenceParams) -> Completion:
        payload = self._build_payload(messages, params)
        response = post_json(
            f"{self.base_url}/v1/messages",
            payload,
            self._headers(),
            timeout=self.timeout,
            max_attempts=self.max_attempts,
        )
        body = response.body

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        for block in body.get("content", []) or []:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                text_parts.append(str(block.get("text", "")))
            elif kind == "thinking":
                reasoning_parts.append(str(block.get("thinking", "")))

        raw_usage = body.get("usage") or {}
        usage = Usage(
            input_tokens=int(raw_usage.get("input_tokens", 0) or 0),
            output_tokens=int(raw_usage.get("output_tokens", 0) or 0),
            cached_input_tokens=int(raw_usage.get("cache_read_input_tokens", 0) or 0),
        )

        stop_reason = str(body.get("stop_reason") or "stop")
        if stop_reason == "refusal":
            # A refusal is a real, recordable outcome, not a transport failure --
            # the turn simply produced no actions. Surfacing it as text keeps the
            # episode running and the event visible in the trace.
            detail = body.get("stop_details") or {}
            text_parts.append(
                f'{{"thoughts": "The model declined this request '
                f'(category: {detail.get("category")!r}).", "actions": []}}'
            )

        return Completion(
            text="".join(text_parts),
            reasoning="\n".join(part for part in reasoning_parts if part),
            usage=usage,
            latency_ms=response.elapsed_ms,
            finish_reason=stop_reason,
            request_id=response.header("request-id"),
            attempts=response.attempts,
            raw=body,
        )

    def stream(self, messages: list[Message], params: InferenceParams) -> Iterator[str]:
        """Not implemented as a true stream; yields the full completion once.

        The benchmark always needs a complete, parseable response before it can
        act, so incremental delivery buys nothing here. Documented rather than
        faked so callers know what they are getting.
        """
        yield self.generate(messages, params).text

    # -- accounting --------------------------------------------------------

    def cost(self, usage: Usage) -> float:
        price = price_for(self.name, self.model)
        if price is None:
            return 0.0
        return price.cost(usage.input_tokens, usage.output_tokens, usage.cached_input_tokens)

    def token_count(self, text: str) -> int:
        """Estimate only.

        Anthropic exposes an exact ``count_tokens`` endpoint, but calling it per
        turn would double the request count and add a network dependency to
        memory trimming. Recorded token *usage* comes from the API response and
        is exact; this estimate is used only for budget enforcement, where every
        provider must be measured the same way.
        """
        return estimate_tokens(text)

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "endpoint": f"{self.base_url}/v1/messages",
            "api_version": self.api_version,
            "capabilities": self.capabilities().to_dict(),
            "pricing": pricing_metadata(self.name, self.model),
        }
