"""Scenario definitions and the loader that finds them.

A scenario is a directory containing ``scenario.json``. Adding one is exactly
that: one directory, no code change, no registry edit. The loader searches the
built-in library first and then any directories given in
``OPENTTD_BENCH_SCENARIO_PATH``, so third-party scenario packs work identically to
shipped ones.

Every scenario is independently versioned. Changing a scenario's parameters
without bumping its ``version`` would silently invalidate recorded episodes, so
the loader refuses a scenario whose recorded digest does not match when a run is
resumed.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from ..core import schema as schema_mod
from ..core.jsonio import dumps, read_json

SCENARIOS_ROOT = Path(__file__).resolve().parent

#: Schema every ``scenario.json`` must satisfy. Enforced at load time so a
#: malformed scenario fails immediately rather than producing a strange episode.
SCENARIO_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scenario_id", "version", "title", "family", "goal", "params"],
    "properties": {
        "scenario_id": {"type": "string", "pattern": r"^[a-z0-9_]+$", "maxLength": 64},
        "version": {"type": "string", "pattern": r"^\d+\.\d+\.\d+$"},
        "title": {"type": "string", "minLength": 1, "maxLength": 120},
        "family": {
            "type": "string",
            "enum": ["startup", "competition", "adverse", "expansion", "recovery", "terrain", "network"],
            "description": "Grouping used by the report and the leaderboard.",
        },
        "goal": {"type": "string", "minLength": 1, "maxLength": 500},
        "description": {"type": "string", "maxLength": 2000},
        "environment": {"type": "string", "enum": ["sim", "openttd"]},
        "seeds": {
            "type": "array",
            "description": "Default seeds. Multi-seed aggregation is mandatory for reporting.",
            "items": {"type": "integer", "minimum": 0},
            "minItems": 1,
            "maxItems": 64,
        },
        "params": {"type": "object"},
        "notes": {"type": "string", "maxLength": 2000},
    },
}


class ScenarioError(ValueError):
    """Raised when a scenario cannot be loaded or does not validate."""


@dataclass(frozen=True)
class Scenario:
    """One versioned benchmark scenario."""

    scenario_id: str
    version: str
    title: str
    family: str
    goal: str
    params: dict[str, Any]
    description: str = ""
    environment: str = "sim"
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    notes: str = ""
    source: str = ""

    @property
    def total_turns(self) -> int:
        return int(self.params.get("turns", 60))

    @property
    def digest(self) -> str:
        """Hash of everything that affects the episode.

        ``source`` and ``notes`` are excluded: where the file lives and what a
        human wrote about it must not change the run identity.
        """
        payload = {
            "scenario_id": self.scenario_id,
            "version": self.version,
            "family": self.family,
            "goal": self.goal,
            "environment": self.environment,
            "params": self.params,
        }
        return hashlib.blake2b(dumps(payload).encode("utf-8"), digest_size=16).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "version": self.version,
            "title": self.title,
            "family": self.family,
            "goal": self.goal,
            "description": self.description,
            "environment": self.environment,
            "seeds": list(self.seeds),
            "params": self.params,
            "notes": self.notes,
            "digest": self.digest,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "") -> "Scenario":
        errors = schema_mod.validate(data, SCENARIO_SCHEMA)
        if errors:
            detail = "; ".join(str(error) for error in errors)
            raise ScenarioError(f"invalid scenario{f' at {source}' if source else ''}: {detail}")
        return cls(
            scenario_id=data["scenario_id"],
            version=data["version"],
            title=data["title"],
            family=data["family"],
            goal=data["goal"],
            params=dict(data["params"]),
            description=data.get("description", ""),
            environment=data.get("environment", "sim"),
            seeds=tuple(data.get("seeds", (0, 1, 2, 3, 4))),
            notes=data.get("notes", ""),
            source=source,
        )


def search_paths() -> list[Path]:
    """Directories searched for scenarios, in priority order."""
    paths = [SCENARIOS_ROOT]
    extra = os.environ.get("OPENTTD_BENCH_SCENARIO_PATH", "")
    for entry in extra.split(os.pathsep):
        entry = entry.strip()
        if entry:
            paths.append(Path(entry).expanduser().resolve())
    return paths


def iter_scenario_files() -> Iterator[Path]:
    """Yield every ``scenario.json`` found, deterministically ordered."""
    seen: set[str] = set()
    for root in search_paths():
        if not root.is_dir():
            continue
        for candidate in sorted(root.glob("*/scenario.json")):
            key = candidate.parent.name
            if key in seen:
                continue
            seen.add(key)
            yield candidate


def load_scenario(scenario_id: str) -> Scenario:
    """Load one scenario by id."""
    for path in iter_scenario_files():
        if path.parent.name == scenario_id:
            return Scenario.from_dict(read_json(path), source=str(path))
    available = ", ".join(sorted(scenario_ids()))
    raise ScenarioError(f"unknown scenario {scenario_id!r}; available: {available}")


def load_all() -> list[Scenario]:
    """Load every discoverable scenario, ordered by id."""
    scenarios = [Scenario.from_dict(read_json(path), source=str(path)) for path in iter_scenario_files()]
    scenarios.sort(key=lambda scenario: scenario.scenario_id)
    return scenarios


def scenario_ids() -> list[str]:
    return sorted(path.parent.name for path in iter_scenario_files())


def load_suite(name: str = "all") -> list[Scenario]:
    """Load a named group of scenarios.

    ``all`` is every scenario; any scenario *family* is also a valid suite name,
    so ``--suite recovery`` runs just the recovery scenarios.
    """
    scenarios = load_all()
    if name == "all":
        return scenarios
    filtered = [scenario for scenario in scenarios if scenario.family == name]
    if not filtered:
        families = sorted({scenario.family for scenario in scenarios})
        raise ScenarioError(
            f"unknown suite {name!r}; use 'all' or a family: {', '.join(families)}"
        )
    return filtered


__all__ = [
    "SCENARIO_SCHEMA",
    "Scenario",
    "ScenarioError",
    "load_all",
    "load_scenario",
    "load_suite",
    "scenario_ids",
]
