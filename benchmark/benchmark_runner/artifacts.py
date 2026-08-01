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
        checkpoint.json                 turn position (deleted on completion)
        checkpoint.sav                  OpenTTD's own savegame at that turn
        replay.jsonl                    append-only action log
        turns/turn-0001/…               the six artefacts above

Writes go through the atomic helpers in :mod:`benchmark.core.jsonio`, so any file
that exists on disk is complete. That is what lets ``episode.json``'s presence
mean "this episode finished", which is how a multi-seed run picks up after a
crash without re-playing the seeds it already has.

The checkpoint pair is written together and read together, and the JSON is
written *after* the savegame, so a half-written pair is detectable: JSON without
a savegame is discarded rather than resumed from.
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
    def checkpoint_file(self) -> Path:
        return self.root / "checkpoint.json"

    @property
    def savegame_file(self) -> Path:
        return self.root / "checkpoint.sav"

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

    def truncate_replay(self, paths: EpisodePaths, turns: int) -> None:
        """Drop replay records for turns beyond ``turns``.

        Those turns did run, but the world they produced was never checkpointed,
        so on resume they are re-played. Leaving their records in would make the
        replay log describe two attempts at the same turn as if they were one
        episode.
        """
        records = self.read_replay(paths)
        kept = [record for record in records if int(record.get("turn", 0)) <= turns]
        if len(kept) == len(records):
            return
        if paths.replay_file.exists():
            paths.replay_file.unlink()
        for record in kept:
            append_jsonl(paths.replay_file, record)

    # -- checkpointing -----------------------------------------------------

    def write_checkpoint(self, paths: EpisodePaths, checkpoint: dict[str, Any]) -> Path:
        """Record the turn position for an already-written savegame.

        Written last, so the pair is only ever readable when both halves exist.
        """
        return write_json(paths.checkpoint_file, checkpoint, indent=None)

    def read_checkpoint(self, paths: EpisodePaths) -> dict[str, Any] | None:
        """The checkpoint, if a complete and readable one exists.

        A checkpoint without its savegame is not a checkpoint -- the JSON alone
        describes a turn position in a world that no longer exists anywhere. Both
        that case and an unreadable file mean the episode starts over, which is
        correct: resuming from something we cannot fully reconstruct would blend
        two different episodes into one recorded result.
        """
        if not (paths.checkpoint_file.exists() and paths.savegame_file.exists()):
            return None
        try:
            return read_json(paths.checkpoint_file)
        except Exception:
            return None

    def clear_checkpoint(self, paths: EpisodePaths) -> None:
        for path in (paths.checkpoint_file, paths.savegame_file):
            if path.exists():
                path.unlink()

    def write_episode(self, paths: EpisodePaths, episode: dict[str, Any]) -> Path:
        path = write_json(paths.episode_file, episode)
        # A finished episode has nothing to resume into, and leaving a savegame
        # per episode behind would quietly grow a results directory by megabytes.
        self.clear_checkpoint(paths)
        return path
