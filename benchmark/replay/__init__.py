"""Replay: reading back an episode from its recorded artefacts.

* **A complete replay reconstructs every action the agent took.** Every proposal,
  every rejection and the reason for it, in order, from the recorded artefacts
  alone -- no environment needed.
* **Re-executing an episode to check it agrees is not possible**, and nothing here
  pretends otherwise. That would need a portable OpenTTD savegame. ``state_digest``
  is recorded as an empty string, and :attr:`EpisodeReplay.recorded_digests`
  returns those blanks rather than inventing a hash nothing can verify.
* **Manual replay editing is a non-goal.** Nothing here writes to a replay log; the
  reader is read-only by construction.

The replay viewer is a static HTML page with a timeline, per-turn action diff,
metric graphs and the full decision history, generated from the same artefacts.
"""

from __future__ import annotations

from .reader import EpisodeReplay, ReplayError, TurnReplay, load_replay
from .viewer import render_replay_viewer

__all__ = [
    "EpisodeReplay",
    "ReplayError",
    "TurnReplay",
    "load_replay",
    "render_replay_viewer",
]
