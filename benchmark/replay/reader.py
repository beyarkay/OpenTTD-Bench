"""Read-only access to a recorded episode.

Deliberately reads the *per-turn artefacts* rather than the rolled-up
``episode.json``. Those files are the primary record -- everything else is derived
from them -- so a reader built on them will still work for an interrupted episode
that never produced a summary, and it can never silently disagree with what the
run actually wrote.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from ..core.jsonio import read_json, read_jsonl


class ReplayError(RuntimeError):
    """Raised when a replay cannot be read or does not hang together."""


@dataclass(frozen=True)
class TurnReplay:
    """One recorded turn, with every artefact available."""

    turn: int
    directory: Path
    state: dict[str, Any]
    prompt: str
    response: str
    parsed_actions: dict[str, Any]
    metrics: dict[str, Any]
    record: dict[str, Any]

    @property
    def date(self) -> str:
        return str(self.record.get("date", ""))

    @property
    def accepted(self) -> list[dict[str, Any]]:
        return [
            entry["action"]
            for entry in self.parsed_actions.get("validation") or []
            if entry.get("accepted")
        ]

    @property
    def rejected(self) -> list[dict[str, Any]]:
        return [
            entry
            for entry in self.parsed_actions.get("validation") or []
            if not entry.get("accepted")
        ]

    @property
    def thoughts(self) -> str:
        return str((self.parsed_actions.get("parsed") or {}).get("thoughts", ""))

    @property
    def notes(self) -> str:
        return str((self.parsed_actions.get("parsed") or {}).get("notes", ""))

    @property
    def plan_goals(self) -> list[str]:
        return list((self.parsed_actions.get("parsed") or {}).get("plan_goals") or [])

    @property
    def reasoning(self) -> str:
        return str(self.parsed_actions.get("reasoning", ""))


@dataclass(frozen=True)
class EpisodeReplay:
    """A whole recorded episode."""

    root: Path
    scenario_id: str
    seed: int
    turns: tuple[TurnReplay, ...]
    replay_log: tuple[dict[str, Any], ...] = ()
    episode: dict[str, Any] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[TurnReplay]:
        return iter(self.turns)

    def __len__(self) -> int:
        return len(self.turns)

    @property
    def recorded_digests(self) -> tuple[str, ...]:
        """The environment state digest recorded after each turn."""
        return tuple(str(record.get("state_digest", "")) for record in self.replay_log)

    @property
    def action_count(self) -> int:
        return sum(len(turn.accepted) for turn in self.turns)


def load_replay(episode_dir: str | Path) -> EpisodeReplay:
    """Load one episode from its directory (``episodes/<scenario>/seed-<n>``)."""
    root = Path(episode_dir)
    if not root.is_dir():
        raise ReplayError(f"{root} is not a directory")

    turns_dir = root / "turns"
    turns: list[TurnReplay] = []
    if turns_dir.is_dir():
        for directory in sorted(turns_dir.iterdir()):
            if not directory.is_dir() or not directory.name.startswith("turn-"):
                continue
            record_path = directory / "turn.json"
            if not record_path.exists():
                # Written last, so its absence means the turn is incomplete. Stop
                # rather than skip: a gap would make later turns unreplayable.
                break
            turns.append(
                TurnReplay(
                    turn=int(directory.name.split("-", 1)[1]),
                    directory=directory,
                    state=read_json(directory / "state.json"),
                    prompt=(directory / "prompt.txt").read_text(encoding="utf-8"),
                    response=(directory / "response.txt").read_text(encoding="utf-8"),
                    parsed_actions=read_json(directory / "parsed_actions.json"),
                    metrics=read_json(directory / "metrics.json"),
                    record=read_json(record_path),
                )
            )

    episode: dict[str, Any] = {}
    if (root / "episode.json").exists():
        episode = read_json(root / "episode.json")

    manifest: dict[str, Any] = {}
    manifest_path = root.parent.parent.parent / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)

    scenario_id = str(episode.get("scenario_id") or root.parent.name)
    seed_text = root.name.replace("seed-", "")
    try:
        seed = int(episode.get("seed", seed_text))
    except (TypeError, ValueError):
        raise ReplayError(f"cannot determine the seed for {root}") from None

    return EpisodeReplay(
        root=root,
        scenario_id=scenario_id,
        seed=seed,
        turns=tuple(turns),
        replay_log=tuple(read_jsonl(root / "replay.jsonl")),
        episode=episode,
        manifest=manifest,
    )


def find_episodes(run_dir: str | Path) -> list[Path]:
    """Every episode directory under a run, deterministically ordered."""
    root = Path(run_dir) / "episodes"
    if not root.is_dir():
        return []
    return sorted(path for path in root.glob("*/seed-*") if path.is_dir())
