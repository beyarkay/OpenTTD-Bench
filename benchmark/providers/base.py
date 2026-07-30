"""The provider adapter contract.

Every model, from every vendor, is reached through :class:`Provider`. The runner
knows nothing about which one it is talking to -- that is what makes the
benchmark provider-independent, and it is why the leaderboard can compare an
Anthropic model against a local Qwen without either getting special treatment.

Adding a provider is one file plus one registry line. See
``benchmark/docs/providers.md``.

**Why raw HTTP rather than vendor SDKs.** Each adapter speaks HTTP directly
through :mod:`benchmark.providers.http`, which uses only the standard library.
Two reasons, both load-bearing for this benchmark specifically:

* *Reproducibility.* "Bit-for-bit reproducible given a pinned benchmark version"
  cannot hold if the request bodies are constructed by four third-party
  libraries whose patch releases silently change defaults, retry behaviour or
  parameter names. Here the exact bytes on the wire are in this repository, under
  version control, and are recorded per turn.
* *Uniformity.* The adapters differ only where the APIs genuinely differ, so
  ``docs/providers.md`` can state precisely what each one does with a shared
  concept like a thinking budget, rather than deferring to an SDK's behaviour.

The cost is that new vendor features need adapter changes rather than an SDK
upgrade. For a benchmark harness that is the right trade; for application code
it usually is not.
"""

from __future__ import annotations

import abc
import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterator

from ..core.jsonio import canonicalise, dumps


class ProviderError(RuntimeError):
    """Base class for provider failures."""


class ProviderConfigError(ProviderError):
    """Raised when a provider is misconfigured, e.g. a missing API key."""


class ProviderRequestError(ProviderError):
    """Raised when the provider rejects or fails to answer a request.

    Carries whether a retry could plausibly succeed, so the runner's retry
    policy does not have to pattern-match on error strings.
    """

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class UnsupportedParameterError(ProviderError):
    """Raised when a run asks for an inference parameter a model cannot accept.

    This is deliberately fatal rather than silently ignored. A run that recorded
    ``temperature=0.0`` in its manifest but ran against a model that rejects
    ``temperature`` would be claiming a reproducibility guarantee it does not
    have.
    """


#: Thinking budgets, ordered. Providers map these onto whatever their API calls
#: the same idea; the *names* are the benchmark's, so a run configured for
#: "medium" thinking means the same thing across the leaderboard.
THINKING_BUDGETS: tuple[str, ...] = ("none", "short", "medium", "long", "unlimited")


@dataclass(frozen=True)
class InferenceParams:
    """Everything that controls decoding, recorded verbatim in the manifest.

    ``temperature`` and ``top_p`` are ``None`` by default rather than 0.0/1.0.
    ``None`` means "do not send this parameter", which is distinct from "send
    zero" -- and the distinction matters, because several current frontier models
    reject the parameter outright. Recording ``None`` is an honest statement that
    decoding was left at the provider's default.
    """

    max_output_tokens: int = 8192
    temperature: float | None = None
    top_p: float | None = None
    thinking: str = "medium"
    #: Provider-side seed, where supported. Never assume it makes output
    #: deterministic; most providers document it as best-effort.
    seed: int | None = None
    stop: tuple[str, ...] = ()
    #: Ask the provider to constrain output to JSON, where supported.
    json_mode: bool = True

    def __post_init__(self) -> None:
        if self.thinking not in THINKING_BUDGETS:
            raise ValueError(
                f"thinking must be one of {THINKING_BUDGETS}, got {self.thinking!r}"
            )
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")

    def to_dict(self) -> dict[str, Any]:
        return canonicalise(
            {
                "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "thinking": self.thinking,
                "seed": self.seed,
                "stop": list(self.stop),
                "json_mode": self.json_mode,
            }
        )


@dataclass(frozen=True)
class Message:
    """One turn of conversation. ``role`` is ``system``, ``user`` or ``assistant``."""

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Usage:
    """Token accounting for one call, normalised across providers."""

    input_tokens: int = 0
    output_tokens: int = 0
    #: Tokens spent on reasoning that is not part of the visible output. Zero for
    #: models without a separate reasoning channel.
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "total_tokens": self.total_tokens,
        }

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
        )


@dataclass(frozen=True)
class Completion:
    """One model response, plus everything worth recording about producing it."""

    text: str
    #: Reasoning summary, when the provider returns one. Recorded, never parsed.
    reasoning: str = ""
    usage: Usage = field(default_factory=Usage)
    latency_ms: int = 0
    finish_reason: str = "stop"
    #: Provider request id, for correlating with vendor-side logs.
    request_id: str = ""
    #: How many attempts the transport needed. >1 means retries happened.
    attempts: int = 1
    #: The raw response body, recorded so a run can be audited without the
    #: provider. Never interpreted by the harness.
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_raw: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": self.text,
            "reasoning": self.reasoning,
            "usage": self.usage.to_dict(),
            "latency_ms": self.latency_ms,
            "finish_reason": self.finish_reason,
            "request_id": self.request_id,
            "attempts": self.attempts,
        }
        if include_raw:
            payload["raw"] = self.raw
        return payload


@dataclass(frozen=True)
class ProviderCapabilities:
    """What a given model will actually accept.

    The runner consults this before a run starts and fails loudly on a mismatch,
    rather than discovering mid-episode that a parameter it recorded was dropped.
    """

    supports_temperature: bool = True
    supports_top_p: bool = True
    supports_seed: bool = False
    supports_json_mode: bool = True
    supports_thinking: bool = False
    supports_streaming: bool = True
    #: Reasoning is billed but never returned, so ``reasoning`` will be empty
    #: even when ``reasoning_tokens`` is non-zero.
    reasoning_opaque: bool = False

    def to_dict(self) -> dict[str, bool]:
        return {
            "supports_temperature": self.supports_temperature,
            "supports_top_p": self.supports_top_p,
            "supports_seed": self.supports_seed,
            "supports_json_mode": self.supports_json_mode,
            "supports_thinking": self.supports_thinking,
            "supports_streaming": self.supports_streaming,
            "reasoning_opaque": self.reasoning_opaque,
        }


class Provider(abc.ABC):
    """Base class for every model adapter."""

    #: Registry name, e.g. ``"anthropic"``.
    name: str = "abstract"

    def __init__(self, model: str, **options: Any) -> None:
        self.model = model
        self.options = options

    # -- required interface ------------------------------------------------

    @abc.abstractmethod
    def generate(self, messages: list[Message], params: InferenceParams) -> Completion:
        """Produce one completion. Must raise :class:`ProviderError` on failure."""

    def stream(self, messages: list[Message], params: InferenceParams) -> Iterator[str]:
        """Yield output incrementally.

        Default implementation calls :meth:`generate` and yields once. Adapters
        override it where the API supports streaming. The benchmark itself never
        needs streaming -- it always waits for a complete, parseable response --
        but the interface is part of the contract because interactive tooling
        built on these adapters does.
        """
        yield self.generate(messages, params).text

    @abc.abstractmethod
    def cost(self, usage: Usage) -> float:
        """Cost of ``usage`` in US dollars."""

    @abc.abstractmethod
    def token_count(self, text: str) -> int:
        """Estimate the token count of ``text``."""

    @abc.abstractmethod
    def metadata(self) -> dict[str, Any]:
        """Identity and configuration, embedded in the run manifest.

        Must include enough to identify what actually answered: provider name,
        model string, endpoint, and any pinned API version.
        """

    def capabilities(self) -> ProviderCapabilities:
        """What this model accepts. Override per adapter."""
        return ProviderCapabilities()

    # -- shared helpers ----------------------------------------------------

    def validate_params(self, params: InferenceParams) -> None:
        """Fail fast when a run's inference parameters are not honourable.

        Called once before an episode starts. Refusing here is the difference
        between a manifest that documents the run and one that misrepresents it.
        """
        caps = self.capabilities()
        problems: list[str] = []
        if params.temperature is not None and not caps.supports_temperature:
            problems.append(
                f"model {self.model!r} does not accept 'temperature'; "
                "leave it unset to use the provider default"
            )
        if params.top_p is not None and not caps.supports_top_p:
            problems.append(
                f"model {self.model!r} does not accept 'top_p'; leave it unset"
            )
        if params.seed is not None and not caps.supports_seed:
            problems.append(f"model {self.model!r} does not accept a request seed")
        if params.thinking != "none" and not caps.supports_thinking:
            problems.append(
                f"model {self.model!r} has no thinking control; set thinking to 'none'"
            )
        if problems:
            raise UnsupportedParameterError("; ".join(problems))

    def config_digest(self) -> str:
        """Stable hash of this provider's configuration.

        Part of the run identity: two runs whose provider configuration differs
        are not the same run, even at the same model version.
        """
        return hashlib.blake2b(dumps(self.metadata()).encode("utf-8"), digest_size=16).hexdigest()

    def close(self) -> None:
        """Release resources. Safe to call more than once."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(model={self.model!r})"


def estimate_tokens(text: str) -> int:
    """A crude, provider-independent token estimate.

    Deliberately not a real tokeniser. Adapters that can count exactly should
    override :meth:`Provider.token_count`; this exists so cost projection and
    memory-budget trimming work before any API call has been made, and so the
    memory budget is enforced identically across providers rather than drifting
    with each vendor's tokeniser.

    The ratio (~3.6 characters per token) is a middle estimate for English prose
    mixed with JSON, which is what these prompts are.
    """
    if not text:
        return 0
    return max(1, int(len(text) / 3.6))
