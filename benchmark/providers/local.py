"""Adapter for any OpenAI-compatible HTTP endpoint.

Covers vLLM, llama.cpp's server, Ollama's compatibility layer, LM Studio, TGI,
SGLang, and self-hosted gateways. Anything that implements
``POST /v1/chat/completions``.

Differences from the hosted OpenAI adapter:

* the base URL is required, and no API key is (many local servers have none);
* capabilities are explicitly configurable, because there is no name convention
  to infer them from -- a local build may or may not accept ``seed``,
  ``response_format`` or a reasoning-effort field;
* cost is zero unless a price is configured. Local inference is not free, but its
  cost is electricity and hardware, not per-token billing, so reporting a
  fabricated dollar figure would be worse than reporting none. The
  fixed-inference-budget leaderboard exists for exactly this case: it compares
  models at equal token budgets rather than equal spend.
"""

from __future__ import annotations

from typing import Any

from .base import ProviderCapabilities, ProviderConfigError, Usage
from .openai import OpenAIProvider
from .pricing import Price


class LocalProvider(OpenAIProvider):
    """An OpenAI-compatible endpoint that is not one of the named vendors."""

    name = "local"

    def __init__(self, model: str = "local-model", **options: Any) -> None:
        base_url = options.get("base_url")
        if not base_url:
            raise ProviderConfigError(
                "the local provider needs 'base_url', e.g. http://127.0.0.1:8000"
            )
        options.setdefault("api_key_env", "LOCAL_API_KEY")
        super().__init__(model, **options)

        # Explicit rather than inferred: a local build's capabilities are a fact
        # about the deployment, and recording a guess would undermine the
        # manifest's purpose.
        self._capabilities = ProviderCapabilities(
            supports_temperature=bool(options.get("supports_temperature", True)),
            supports_top_p=bool(options.get("supports_top_p", True)),
            supports_seed=bool(options.get("supports_seed", True)),
            supports_json_mode=bool(options.get("supports_json_mode", False)),
            supports_thinking=bool(options.get("supports_thinking", False)),
            supports_streaming=bool(options.get("supports_streaming", True)),
            reasoning_opaque=bool(options.get("reasoning_opaque", False)),
        )
        self.requires_api_key = bool(options.get("requires_api_key", False))

        price = options.get("price")
        self._price: Price | None = None
        if isinstance(price, dict):
            self._price = Price(
                input_per_mtok=float(price.get("input_per_mtok", 0.0)),
                output_per_mtok=float(price.get("output_per_mtok", 0.0)),
                cached_input_per_mtok=(
                    float(price["cached_input_per_mtok"])
                    if price.get("cached_input_per_mtok") is not None
                    else None
                ),
            )

        #: Extra body fields merged into every request, for server-specific knobs
        #: (``chat_template_kwargs``, ``guided_json``, ...). Recorded in the
        #: manifest, since they change results.
        self.extra_body: dict[str, Any] = dict(options.get("extra_body") or {})

    @property
    def is_reasoning_model(self) -> bool:
        return self._capabilities.supports_thinking

    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    def _headers(self) -> dict[str, str]:
        if self.requires_api_key:
            return super()._headers()
        # Many local servers ignore Authorization entirely; send it only when the
        # env var happens to be set, so no key is required to run.
        import os

        key = os.environ.get(self._api_key_env, "").strip()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _build_payload(self, messages: list[Any], params: Any) -> dict[str, Any]:
        payload = super()._build_payload(messages, params)
        payload.update(self.extra_body)
        return payload

    def cost(self, usage: Usage) -> float:
        if self._price is None:
            return 0.0
        return self._price.cost(usage.input_tokens, usage.output_tokens, usage.cached_input_tokens)

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "endpoint": f"{self.base_url}/v1/chat/completions",
            "capabilities": self._capabilities.to_dict(),
            "extra_body": self.extra_body,
            "pricing": {
                "as_of": None,
                "pricing_known": self._price is not None,
                "price": self._price.to_dict() if self._price else None,
            },
        }
