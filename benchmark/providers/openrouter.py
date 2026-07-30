"""OpenRouter adapter.

OpenRouter exposes an OpenAI-compatible surface, so this subclasses
:class:`~benchmark.providers.openai.OpenAIProvider` and changes only what
genuinely differs:

* the base URL, auth env var and attribution headers;
* model IDs are ``vendor/model``, so reasoning detection cannot key off OpenAI's
  naming -- it looks at the whole slug;
* the response carries per-request cost, which is authoritative and used in
  preference to the local price table;
* ``provider.order`` / ``provider.allow_fallbacks`` are pinned by default, because
  OpenRouter otherwise routes the same model to different upstream hosts between
  requests, and a benchmark that silently changed hosts mid-run would not be
  comparing one thing.
"""

from __future__ import annotations

from typing import Any

from .base import Completion, InferenceParams, Message, ProviderCapabilities, Usage
from .http import post_json, require_env
from .openai import OpenAIProvider

DEFAULT_BASE_URL = "https://openrouter.ai/api"

#: Slug fragments that indicate a reasoning-capable model.
_REASONING_FRAGMENTS: tuple[str, ...] = (
    "gpt-5",
    "o1",
    "o3",
    "o4",
    "claude-opus",
    "claude-fable",
    "claude-sonnet",
    "gemini-3",
    "gemini-2.5",
    "deepseek-r",
    "qwen3",
    "thinking",
    "reasoner",
)


class OpenRouterProvider(OpenAIProvider):
    """Talks to OpenRouter's OpenAI-compatible endpoint."""

    name = "openrouter"

    def __init__(self, model: str = "anthropic/claude-opus-5", **options: Any) -> None:
        options.setdefault("base_url", DEFAULT_BASE_URL)
        options.setdefault("api_key_env", "OPENROUTER_API_KEY")
        super().__init__(model, **options)
        self.referer = str(options.get("referer") or "https://github.com/beyarkay/OpenTTD-Bench")
        self.title = str(options.get("title") or "OpenTTD-Bench")
        #: Pin upstream routing unless a config explicitly opts out.
        self.pin_provider = bool(options.get("pin_provider", True))
        self.upstream_order = list(options.get("provider_order") or [])

    @property
    def is_reasoning_model(self) -> bool:
        if self._force_reasoning is not None:
            return bool(self._force_reasoning)
        lowered = self.model.lower()
        return any(fragment in lowered for fragment in _REASONING_FRAGMENTS)

    def capabilities(self) -> ProviderCapabilities:
        base = super().capabilities()
        # OpenRouter normalises sampling parameters across upstreams: it accepts
        # them for every model and drops those the upstream rejects. That is
        # convenient but means the value is not guaranteed to be honoured, so the
        # benchmark treats them as unsupported rather than record a parameter that
        # may have had no effect.
        return ProviderCapabilities(
            supports_temperature=False,
            supports_top_p=False,
            supports_seed=base.supports_seed,
            supports_json_mode=base.supports_json_mode,
            supports_thinking=base.supports_thinking,
            supports_streaming=True,
            reasoning_opaque=False,
        )

    def _headers(self) -> dict[str, str]:
        if self._api_key is None:
            self._api_key = require_env(self._api_key_env, provider=self.name)
        return {
            "Authorization": f"Bearer {self._api_key}",
            # OpenRouter uses these for attribution in its dashboards.
            "HTTP-Referer": self.referer,
            "X-Title": self.title,
        }

    def _build_payload(self, messages: list[Message], params: InferenceParams) -> dict[str, Any]:
        payload = super()._build_payload(messages, params)
        if self.pin_provider:
            routing: dict[str, Any] = {"allow_fallbacks": False}
            if self.upstream_order:
                routing["order"] = self.upstream_order
            payload["provider"] = routing
        # Ask for usage accounting including OpenRouter's own cost figure.
        payload["usage"] = {"include": True}
        return payload

    def generate(self, messages: list[Message], params: InferenceParams) -> Completion:
        payload = self._build_payload(messages, params)
        response = post_json(
            f"{self.base_url}/v1/chat/completions",
            payload,
            self._headers(),
            timeout=self.timeout,
            max_attempts=self.max_attempts,
        )
        return self._parse(
            response.body, response.elapsed_ms, response.attempts, response.header("x-request-id")
        )

    def cost(self, usage: Usage) -> float:
        """Fall back to the price table; :meth:`reported_cost` is preferred."""
        return super().cost(usage)

    def reported_cost(self, completion: Completion) -> float | None:
        """The cost OpenRouter reports for this call, if present.

        Authoritative in a way the local table cannot be: it reflects the actual
        upstream that served the request.
        """
        usage = completion.raw.get("usage") or {}
        value = usage.get("cost")
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def metadata(self) -> dict[str, Any]:
        data = super().metadata()
        data["provider"] = self.name
        data["routing_pinned"] = self.pin_provider
        data["provider_order"] = self.upstream_order
        return data
