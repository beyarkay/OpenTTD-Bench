"""Provider registry.

Adding a provider is one module plus one line in :data:`_FACTORIES`. Factories are
lazy so importing the registry does not import every adapter.
"""

from __future__ import annotations

from typing import Any, Callable

from .base import (
    Completion,
    InferenceParams,
    Message,
    Provider,
    ProviderCapabilities,
    ProviderConfigError,
    ProviderError,
    ProviderRequestError,
    THINKING_BUDGETS,
    UnsupportedParameterError,
    Usage,
)

_FACTORIES: dict[str, Callable[..., Provider]] = {}


def _load(module: str, attribute: str) -> Callable[..., Provider]:
    def factory(model: str, **options: Any) -> Provider:
        import importlib

        loaded = importlib.import_module(f".{module}", __name__)
        return getattr(loaded, attribute)(model, **options)

    return factory


_FACTORIES["anthropic"] = _load("anthropic", "AnthropicProvider")
_FACTORIES["openai"] = _load("openai", "OpenAIProvider")
_FACTORIES["openrouter"] = _load("openrouter", "OpenRouterProvider")
_FACTORIES["local"] = _load("local", "LocalProvider")
_FACTORIES["codex"] = _load("codex", "CodexProvider")
_FACTORIES["mock"] = _load("scripted", "MockProvider")
_FACTORIES["heuristic"] = _load("scripted", "HeuristicProvider")


def create_provider(name: str, model: str, **options: Any) -> Provider:
    """Instantiate the provider registered under ``name``."""
    try:
        factory = _FACTORIES[name]
    except KeyError:
        raise KeyError(
            f"unknown provider {name!r}; available: {', '.join(sorted(_FACTORIES))}"
        ) from None
    return factory(model, **options)


def provider_names() -> list[str]:
    return sorted(_FACTORIES)


__all__ = [
    "Completion",
    "InferenceParams",
    "Message",
    "Provider",
    "ProviderCapabilities",
    "ProviderConfigError",
    "ProviderError",
    "ProviderRequestError",
    "THINKING_BUDGETS",
    "UnsupportedParameterError",
    "Usage",
    "create_provider",
    "provider_names",
]
