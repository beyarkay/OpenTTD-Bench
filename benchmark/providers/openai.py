"""OpenAI Chat Completions adapter.

Uses ``/v1/chat/completions`` rather than the newer Responses API because it is
the shape the whole OpenAI-compatible ecosystem implements -- which lets
:mod:`benchmark.providers.local` and :mod:`benchmark.providers.openrouter` reuse
this adapter's request construction instead of duplicating it.

Reasoning models on this API take ``reasoning_effort`` and reject sampling
parameters. As with the Anthropic adapter, a run that asks for an unsupported
parameter fails rather than having it silently dropped.
"""

from __future__ import annotations

from typing import Any

from .base import (
    Completion,
    InferenceParams,
    Message,
    Provider,
    ProviderCapabilities,
    Usage,
    estimate_tokens,
)
from .http import post_json, require_env
from .pricing import price_for, pricing_metadata

DEFAULT_BASE_URL = "https://api.openai.com"

#: ``reasoning_effort`` value for each benchmark thinking budget.
_EFFORT_BY_BUDGET: dict[str, str] = {
    "none": "minimal",
    "short": "low",
    "medium": "medium",
    "long": "high",
    "unlimited": "high",
}

#: Name fragments that indicate a reasoning model: takes ``reasoning_effort``,
#: rejects ``temperature``/``top_p``.
_REASONING_FRAGMENTS: tuple[str, ...] = ("gpt-5", "o1", "o3", "o4")


class OpenAIProvider(Provider):
    """Talks to ``POST /v1/chat/completions``."""

    name = "openai"

    def __init__(self, model: str = "gpt-5.6", **options: Any) -> None:
        super().__init__(model, **options)
        self.base_url = str(options.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = float(options.get("timeout", 600.0))
        self.max_attempts = int(options.get("max_attempts", 4))
        self._api_key_env = str(options.get("api_key_env") or "OPENAI_API_KEY")
        self._api_key: str | None = None
        #: Adapters that reuse this class (OpenRouter, local servers) override
        #: capability detection, because their model naming differs.
        self._force_reasoning: bool | None = options.get("reasoning_model")

    # -- capabilities ------------------------------------------------------

    @property
    def is_reasoning_model(self) -> bool:
        if self._force_reasoning is not None:
            return bool(self._force_reasoning)
        lowered = self.model.lower()
        return any(fragment in lowered for fragment in _REASONING_FRAGMENTS)

    def capabilities(self) -> ProviderCapabilities:
        reasoning = self.is_reasoning_model
        return ProviderCapabilities(
            supports_temperature=not reasoning,
            supports_top_p=not reasoning,
            supports_seed=True,
            supports_json_mode=True,
            supports_thinking=reasoning,
            supports_streaming=True,
            reasoning_opaque=True,
        )

    # -- request construction ----------------------------------------------

    def _headers(self) -> dict[str, str]:
        if self._api_key is None:
            self._api_key = require_env(self._api_key_env, provider=self.name)
        return {"Authorization": f"Bearer {self._api_key}"}

    def _build_payload(self, messages: list[Message], params: InferenceParams) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message.to_dict() for message in messages],
        }
        caps = self.capabilities()

        # Reasoning models cap total tokens including reasoning, under a
        # different parameter name.
        if caps.supports_thinking:
            payload["max_completion_tokens"] = params.max_output_tokens
            payload["reasoning_effort"] = _EFFORT_BY_BUDGET[params.thinking]
        else:
            payload["max_tokens"] = params.max_output_tokens

        if params.temperature is not None and caps.supports_temperature:
            payload["temperature"] = params.temperature
        if params.top_p is not None and caps.supports_top_p:
            payload["top_p"] = params.top_p
        if params.seed is not None and caps.supports_seed:
            payload["seed"] = params.seed
        if params.stop:
            payload["stop"] = list(params.stop)
        if params.json_mode and caps.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    # -- generation --------------------------------------------------------

    def generate(self, messages: list[Message], params: InferenceParams) -> Completion:
        payload = self._build_payload(messages, params)
        response = post_json(
            f"{self.base_url}/v1/chat/completions",
            payload,
            self._headers(),
            timeout=self.timeout,
            max_attempts=self.max_attempts,
        )
        return self._parse(response.body, response.elapsed_ms, response.attempts, response.header("x-request-id"))

    def _parse(
        self, body: dict[str, Any], elapsed_ms: int, attempts: int, request_id: str
    ) -> Completion:
        choices = body.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        finish_reason = str(choices[0].get("finish_reason") or "stop") if choices else "stop"

        raw_usage = body.get("usage") or {}
        details = raw_usage.get("completion_tokens_details") or {}
        prompt_details = raw_usage.get("prompt_tokens_details") or {}
        usage = Usage(
            input_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
            reasoning_tokens=int(details.get("reasoning_tokens", 0) or 0),
            cached_input_tokens=int(prompt_details.get("cached_tokens", 0) or 0),
        )

        # Some OpenAI-compatible servers expose reasoning as a sibling field.
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""

        return Completion(
            text=str(message.get("content") or ""),
            reasoning=str(reasoning),
            usage=usage,
            latency_ms=elapsed_ms,
            finish_reason=finish_reason,
            request_id=request_id or str(body.get("id") or ""),
            attempts=attempts,
            raw=body,
        )

    # -- accounting --------------------------------------------------------

    def cost(self, usage: Usage) -> float:
        price = price_for(self.name, self.model)
        if price is None:
            return 0.0
        return price.cost(usage.input_tokens, usage.output_tokens, usage.cached_input_tokens)

    def token_count(self, text: str) -> int:
        return estimate_tokens(text)

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "endpoint": f"{self.base_url}/v1/chat/completions",
            "capabilities": self.capabilities().to_dict(),
            "pricing": pricing_metadata(self.name, self.model),
        }
