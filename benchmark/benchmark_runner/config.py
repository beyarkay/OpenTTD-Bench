"""Run configuration, and the identity derived from it.

The critique in the brief is right that separating model capability from agent
scaffolding is the hard part: memory, planning loops, retry policy and prompt
version can matter as much as the model. So the *whole* agent configuration is a
first-class, versioned, hashed object recorded next to every result, and the
leaderboard groups by it. Two results with different
:attr:`AgentConfig.digest` values are not comparable, and the report says so.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..core.jsonio import dumps, read_json
from ..providers.base import InferenceParams, THINKING_BUDGETS
from ..version import BENCHMARK_VERSION, DEFAULT_PROMPT_VERSION, PROTOCOL_VERSION

#: Memory modes. ``stateless`` shows only the current observation; ``stateful``
#: also carries the agent's own notes, plans and a rolling summary.
MEMORY_MODES: tuple[str, ...] = ("stateless", "stateful")

#: Preset memory budgets in tokens, for readability in configs.
MEMORY_BUDGET_PRESETS: dict[str, int] = {
    "16k": 16_000,
    "64k": 64_000,
    "256k": 256_000,
    "1m": 1_000_000,
}


class ConfigError(ValueError):
    """Raised when a configuration is invalid or internally inconsistent."""


@dataclass(frozen=True)
class AgentConfig:
    """The scaffolding around the model.

    Every field here changes results, which is why they are all hashed into
    :attr:`digest` and reported alongside the score.
    """

    #: ``stateless`` or ``stateful``.
    memory_mode: str = "stateful"
    #: Token ceiling for carried-forward memory. Enforced by trimming oldest first.
    memory_budget_tokens: int = 64_000
    #: How many past turns of notes to retain before summarising.
    memory_recent_turns: int = 8
    #: Prompt template family.
    prompt_version: str = DEFAULT_PROMPT_VERSION
    #: Attempts allowed when a response cannot be parsed into valid JSON. Retries
    #: get an explicit repair instruction; they are counted and reported.
    parse_retries: int = 2
    #: Attempts allowed on a retryable provider error before the run fails.
    provider_retries: int = 3
    #: Hard cap on actions executed per turn. Actions beyond it are rejected and
    #: recorded, which bounds cost and prevents one turn from rewriting the map.
    max_actions_per_turn: int = 40
    #: Whether to send the previous turn's action results and world events back.
    #: Off makes the benchmark much harder and is reported as a distinct
    #: configuration rather than a variant of the same one.
    feedback_enabled: bool = True

    def __post_init__(self) -> None:
        if self.memory_mode not in MEMORY_MODES:
            raise ConfigError(f"memory_mode must be one of {MEMORY_MODES}, got {self.memory_mode!r}")
        if self.memory_budget_tokens < 0:
            raise ConfigError("memory_budget_tokens cannot be negative")
        if self.max_actions_per_turn < 1:
            raise ConfigError("max_actions_per_turn must be at least 1")
        if self.parse_retries < 0 or self.provider_retries < 0:
            raise ConfigError("retry counts cannot be negative")

    @property
    def digest(self) -> str:
        """Stable hash of the scaffolding."""
        return hashlib.blake2b(dumps(asdict(self)).encode("utf-8"), digest_size=16).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["digest"] = self.digest
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentConfig":
        budget = data.get("memory_budget_tokens", 64_000)
        if isinstance(budget, str):
            key = budget.strip().lower()
            if key not in MEMORY_BUDGET_PRESETS:
                raise ConfigError(
                    f"memory_budget_tokens {budget!r} is not a preset; "
                    f"use one of {sorted(MEMORY_BUDGET_PRESETS)} or an integer"
                )
            budget = MEMORY_BUDGET_PRESETS[key]
        known = {field_name for field_name in cls.__dataclass_fields__}
        unknown = set(data) - known - {"digest"}
        if unknown:
            raise ConfigError(f"unknown agent config keys: {sorted(unknown)}")
        return cls(
            memory_mode=data.get("memory_mode", "stateful"),
            memory_budget_tokens=int(budget),
            memory_recent_turns=int(data.get("memory_recent_turns", 8)),
            prompt_version=data.get("prompt_version", DEFAULT_PROMPT_VERSION),
            parse_retries=int(data.get("parse_retries", 2)),
            provider_retries=int(data.get("provider_retries", 3)),
            max_actions_per_turn=int(data.get("max_actions_per_turn", 40)),
            feedback_enabled=bool(data.get("feedback_enabled", True)),
        )


@dataclass(frozen=True)
class ProviderConfig:
    """Which model to call, and how."""

    name: str = "heuristic"
    model: str = "heuristic-v1"
    options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "model": self.model, "options": dict(self.options)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProviderConfig":
        return cls(
            name=data.get("name", "heuristic"),
            model=data.get("model", "heuristic-v1"),
            options=dict(data.get("options") or {}),
        )


@dataclass(frozen=True)
class RunConfig:
    """A complete, self-describing benchmark run."""

    #: Human-readable label for the run, used in the output directory name.
    run_name: str = "run"
    #: Environment to run in. Empty means "whatever the scenario declares", which
    #: is the common case; setting it here overrides the scenario. Without the
    #: empty default a scenario's own choice could never be honoured, because a
    #: config default would always win and the CLI flag would look like it did
    #: nothing.
    environment: str = ""
    #: Options passed to the environment adapter, recorded in the manifest because
    #: an environment configured differently is a different experiment.
    environment_options: dict[str, Any] = field(default_factory=dict)
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    inference: InferenceParams = field(default_factory=InferenceParams)
    agent: AgentConfig = field(default_factory=AgentConfig)
    #: Scenario ids to run. Empty means use ``suite``.
    scenarios: tuple[str, ...] = ()
    #: Named suite, used when ``scenarios`` is empty.
    suite: str = "all"
    #: Seeds per scenario. Empty means each scenario's own default seeds.
    seeds: tuple[int, ...] = ()
    #: Override the per-scenario turn count. Zero means use the scenario's own.
    max_turns: int = 0
    output_dir: str = "results"
    #: Continue an interrupted run instead of starting fresh.
    resume: bool = True
    #: Stop the whole run on the first unrecoverable episode error rather than
    #: recording the failure and continuing.
    fail_fast: bool = False

    def __post_init__(self) -> None:
        if self.inference.thinking not in THINKING_BUDGETS:
            raise ConfigError(f"inference.thinking must be one of {THINKING_BUDGETS}")
        if self.environment and self.environment not in ("sim", "openttd"):
            raise ConfigError(f"unknown environment {self.environment!r}")
        # Checked here rather than at first use: discovering a mistyped provider
        # name after an hour of episodes have run is a waste of an experiment.
        from ..providers import provider_names

        if self.provider.name not in provider_names():
            raise ConfigError(
                f"unknown provider {self.provider.name!r}; "
                f"available: {', '.join(provider_names())}"
            )

    # -- identity ----------------------------------------------------------

    @property
    def digest(self) -> str:
        """Hash of everything that affects results.

        Excludes ``output_dir``, ``resume``, ``fail_fast`` and ``run_name``: where
        results are written and how failures are handled must not change the
        identity of the run.
        """
        payload = {
            "benchmark_version": BENCHMARK_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "environment": self.environment,
            "environment_options": dict(self.environment_options),
            "provider": self.provider.to_dict(),
            "inference": self.inference.to_dict(),
            "agent": self.agent.to_dict(),
            "max_turns": self.max_turns,
        }
        return hashlib.blake2b(dumps(payload).encode("utf-8"), digest_size=16).hexdigest()

    @property
    def run_id(self) -> str:
        """Directory-safe run identifier.

        Derived from configuration rather than a timestamp, so re-running the same
        configuration lands in the same directory and resume works without the
        caller having to remember a name.
        """
        safe_name = "".join(
            character if character.isalnum() or character in "-_" else "-"
            for character in self.run_name
        ).strip("-")
        safe_model = "".join(
            character if character.isalnum() or character in "-_." else "-"
            for character in self.provider.model
        ).strip("-")
        return f"{safe_name}__{self.provider.name}__{safe_model}__{self.digest[:10]}"

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir).expanduser() / self.run_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "environment": self.environment,
            "environment_options": dict(self.environment_options),
            "provider": self.provider.to_dict(),
            "inference": self.inference.to_dict(),
            "agent": self.agent.to_dict(),
            "scenarios": list(self.scenarios),
            "suite": self.suite,
            "seeds": list(self.seeds),
            "max_turns": self.max_turns,
            "output_dir": self.output_dir,
            "resume": self.resume,
            "fail_fast": self.fail_fast,
            "digest": self.digest,
            "run_id": self.run_id,
        }

    # -- loading -----------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        known = {field_name for field_name in cls.__dataclass_fields__} | {"digest", "run_id"}
        unknown = set(data) - known
        if unknown:
            raise ConfigError(
                f"unknown config keys: {sorted(unknown)}; known keys: {sorted(known)}"
            )
        inference_data = dict(data.get("inference") or {})
        stop = inference_data.pop("stop", ())
        inference = InferenceParams(
            max_output_tokens=int(inference_data.get("max_output_tokens", 8192)),
            temperature=_optional_float(inference_data.get("temperature")),
            top_p=_optional_float(inference_data.get("top_p")),
            thinking=str(inference_data.get("thinking", "medium")),
            seed=_optional_int(inference_data.get("seed")),
            stop=tuple(stop or ()),
            json_mode=bool(inference_data.get("json_mode", True)),
        )
        return cls(
            run_name=data.get("run_name", "run"),
            environment=data.get("environment", ""),
            environment_options=dict(data.get("environment_options") or {}),
            provider=ProviderConfig.from_dict(data.get("provider") or {}),
            inference=inference,
            agent=AgentConfig.from_dict(data.get("agent") or {}),
            scenarios=tuple(data.get("scenarios") or ()),
            suite=data.get("suite", "all"),
            seeds=tuple(data.get("seeds") or ()),
            max_turns=int(data.get("max_turns", 0)),
            output_dir=data.get("output_dir", "results"),
            resume=bool(data.get("resume", True)),
            fail_fast=bool(data.get("fail_fast", False)),
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "RunConfig":
        """Load a config from JSON, or from YAML when PyYAML is available.

        JSON is always supported because it needs no dependency; YAML is a
        convenience. Shipped configs are JSON so a fresh checkout can run the
        benchmark with nothing installed.
        """
        target = Path(path)
        text = target.read_text(encoding="utf-8")
        if target.suffix in (".yaml", ".yml"):
            try:
                import yaml  # type: ignore[import-untyped]
            except ImportError:  # pragma: no cover - depends on environment
                raise ConfigError(
                    f"{target} is YAML but PyYAML is not installed; "
                    "convert it to JSON or install PyYAML"
                ) from None
            data = yaml.safe_load(text)
        else:
            data = read_json(target)
        if not isinstance(data, dict):
            raise ConfigError(f"{target} must contain an object at the top level")
        return cls.from_dict(data)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)
