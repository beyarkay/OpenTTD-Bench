"""On-disk layout for a run, and the per-turn artefacts that make it replayable.

Every turn records six things, all of them:

* ``state.json`` -- the observation the agent saw, byte-identical
* ``prompt.txt`` -- the exact prompt sent
* ``response.txt`` -- the raw model output
* ``parsed_actions.json`` -- what the parser made of it, plus validation results
* ``metrics.json`` -- the metric snapshot after the turn
* ``turn.json`` -- timing, usage, cost and the environment's turn report

Nothing is hidden and nothing is summarised away. That is what allows an
independent party to recompute every metric, derive different ones, or re-prompt a
different model from the same states -- which the brief asks for explicitly.

Directory layout::

    results/<run_id>/
      manifest.json                     run identity and full configuration
      run_summary.json                  aggregate results once complete
      report.html                       static human-readable report
      episodes/<scenario_id>/seed-<n>/
        episode.json                    per-episode result and metrics
        replay.jsonl                    append-only action log
        turns/turn-0001/…               the six artefacts above

Writes go through the atomic helpers in :mod:`benchmark.core.jsonio`, so any file
that exists on disk is complete. That is what lets ``episode.json``'s presence
mean "this episode finished", which is how a multi-seed run picks up after a
crash without re-playing the seeds it already has.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.jsonio import append_jsonl, read_json, read_jsonl, write_json, write_text


@dataclass(frozen=True)
class EpisodePaths:
    """Filesystem locations for one (scenario, seed) episode."""

    root: Path

    @property
    def episode_file(self) -> Path:
        return self.root / "episode.json"

    @property
    def replay_file(self) -> Path:
        return self.root / "replay.jsonl"

    @property
    def turns_dir(self) -> Path:
        return self.root / "turns"

    def turn_dir(self, turn: int) -> Path:
        """One-based, zero-padded so lexical order matches chronological order."""
        return self.turns_dir / f"turn-{turn:04d}"

    @property
    def is_complete(self) -> bool:
        return self.episode_file.exists()


class RunArtifacts:
    """Creates and locates every file a run writes."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- run level ---------------------------------------------------------

    @property
    def manifest_file(self) -> Path:
        return self.root / "manifest.json"

    @property
    def summary_file(self) -> Path:
        return self.root / "run_summary.json"

    @property
    def report_file(self) -> Path:
        return self.root / "report.html"

    @property
    def episodes_dir(self) -> Path:
        return self.root / "episodes"

    def write_manifest(self, manifest: dict[str, Any]) -> Path:
        return write_json(self.manifest_file, manifest)

    def read_manifest(self) -> dict[str, Any] | None:
        if not self.manifest_file.exists():
            return None
        return read_json(self.manifest_file)

    def write_summary(self, summary: dict[str, Any]) -> Path:
        return write_json(self.summary_file, summary)

    # -- episode level -----------------------------------------------------

    def episode_paths(self, scenario_id: str, seed: int) -> EpisodePaths:
        return EpisodePaths(self.episodes_dir / scenario_id / f"seed-{seed}")

    def iter_episode_files(self) -> list[Path]:
        """Every completed ``episode.json``, deterministically ordered."""
        if not self.episodes_dir.is_dir():
            return []
        return sorted(self.episodes_dir.glob("*/seed-*/episode.json"))

    def load_episodes(self) -> list[dict[str, Any]]:
        return [read_json(path) for path in self.iter_episode_files()]

    # -- turn artefacts ----------------------------------------------------

    def write_turn(
        self,
        paths: EpisodePaths,
        turn: int,
        *,
        state: dict[str, Any],
        prompt: str,
        response: str,
        parsed_actions: dict[str, Any],
        metrics: dict[str, Any],
        turn_record: dict[str, Any],
    ) -> Path:
        """Write all six artefacts for one turn.

        ``turn.json`` is written last, so its presence means the turn's record is
        complete, and a turn interrupted mid-write is not mistaken for one that
        happened.
        """
        directory = paths.turn_dir(turn)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "state.json", state)
        write_text(directory / "prompt.txt", prompt)
        write_text(directory / "response.txt", response)
        write_json(directory / "parsed_actions.json", parsed_actions)
        write_json(directory / "metrics.json", metrics)
        write_json(directory / "turn.json", turn_record)
        return directory

    def append_replay(self, paths: EpisodePaths, record: dict[str, Any]) -> None:
        append_jsonl(paths.replay_file, record)

    def read_replay(self, paths: EpisodePaths) -> list[dict[str, Any]]:
        return read_jsonl(paths.replay_file)

    def completed_turns(self, paths: EpisodePaths) -> int:
        """How many turns are fully recorded on disk.

        Counts only turns whose ``turn.json`` exists, so a turn interrupted
        mid-write is treated as not having happened.
        """
        if not paths.turns_dir.is_dir():
            return 0
        count = 0
        for turn in range(1, 100_000):
            if not (paths.turn_dir(turn) / "turn.json").exists():
                break
            count = turn
        return count

    def discard_turns_after(self, paths: EpisodePaths, turn: int) -> int:
        """Remove turn directories beyond ``turn``.

        Called before an episode starts, because episodes always start over.
        Without it, turn directories left by an interrupted process would be
        mistaken for this episode's data by anything that globs the turns
        directory, and the tail of a dead run would be read as the head of a live
        one.
        """
        if not paths.turns_dir.is_dir():
            return 0
        removed = 0
        for candidate in sorted(paths.turns_dir.iterdir()):
            if not candidate.is_dir() or not candidate.name.startswith("turn-"):
                continue
            try:
                index = int(candidate.name.split("-", 1)[1])
            except ValueError:
                continue
            if index > turn:
                shutil.rmtree(candidate)
                removed += 1
        return removed

    def write_episode(self, paths: EpisodePaths, episode: dict[str, Any]) -> Path:
        return write_json(paths.episode_file, episode)
