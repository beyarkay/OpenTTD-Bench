"""Replay: reconstructing an episode from its recorded artefacts.

Two guarantees the brief asks for are implemented here:

* **"A complete replay can reconstruct every action taken by the agent."**
  :func:`reconstruct` re-executes the recorded accepted actions against a fresh
  environment at the same seed and compares the resulting state digest, turn by
  turn, against the digests recorded during the original run. If any turn
  diverges, replay fails loudly and says which turn -- that check is the actual
  proof of determinism, not a claim about it.
* **"Manual replay editing" is a non-goal.** Nothing here writes to a replay log.
  The reader is read-only by construction.

The replay viewer is a static HTML page with a timeline, per-turn action diff,
metric graphs and the full decision history, generated from the same artefacts.
"""

from __future__ import annotations

from .reader import EpisodeReplay, ReplayError, TurnReplay, load_replay
from .reconstruct import ReconstructionResult, reconstruct
from .viewer import render_replay_viewer

__all__ = [
    "EpisodeReplay",
    "ReconstructionResult",
    "ReplayError",
    "TurnReplay",
    "load_replay",
    "reconstruct",
    "render_replay_viewer",
]
