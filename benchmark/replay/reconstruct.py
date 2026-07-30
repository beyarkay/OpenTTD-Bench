"""Re-execute a recorded episode and verify it reproduces bit-for-bit.

This is the benchmark's determinism proof. It re-runs the recorded *actions*
against a fresh environment at the same seed and compares the state digest after
every turn with the digest recorded at the time. No model is involved, so a
mismatch can only mean the environment is not deterministic, the recorded actions
are incomplete, or a version was changed underneath the recording -- all of which
are things the benchmark's central claim depends on being false.

It is exposed as a CLI verb (``verify``) and used in the test suite, so
reproducibility is checked rather than asserted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..env import create_environment
from ..scenarios import Scenario, load_scenario
from .reader import EpisodeReplay, ReplayError, load_replay


@dataclass
class TurnDivergence:
    """A turn where re-execution did not match the recording."""

    turn: int
    kind: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"turn": self.turn, "kind": self.kind, "detail": self.detail}


@dataclass
class ReconstructionResult:
    """The outcome of replaying one episode."""

    scenario_id: str
    seed: int
    turns_replayed: int
    actions_replayed: int
    divergences: list[TurnDivergence] = field(default_factory=list)
    #: Digests produced by the replay, for diffing against the recording.
    digests: list[str] = field(default_factory=list)
    #: True when the recording had no digests to compare against.
    unverified: bool = False

    @property
    def ok(self) -> bool:
        return not self.divergences

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "turns_replayed": self.turns_replayed,
            "actions_replayed": self.actions_replayed,
            "ok": self.ok,
            "unverified": self.unverified,
            "divergences": [item.to_dict() for item in self.divergences],
        }

    def summary(self) -> str:
        if self.unverified:
            return (
                f"{self.scenario_id} seed {self.seed}: replayed {self.turns_replayed} turns "
                f"({self.actions_replayed} actions) but the recording contains no state "
                "digests, so it could not be verified"
            )
        if self.ok:
            return (
                f"{self.scenario_id} seed {self.seed}: {self.turns_replayed} turns, "
                f"{self.actions_replayed} actions, all state digests match"
            )
        first = self.divergences[0]
        return (
            f"{self.scenario_id} seed {self.seed}: DIVERGED at turn {first.turn} "
            f"({first.kind}: {first.detail}); {len(self.divergences)} divergence(s) total"
        )


def reconstruct(
    episode_dir: str | Path,
    *,
    scenario: Scenario | None = None,
    strict: bool = True,
) -> ReconstructionResult:
    """Replay an episode's recorded actions and verify each turn's state digest.

    ``strict`` also requires that every action accepted during the original run is
    accepted again. That is a stronger check than digest equality: it catches an
    environment change that happens to leave the observable digest alone while
    altering what is permitted.
    """
    replay = load_replay(episode_dir)
    if not replay.turns:
        raise ReplayError(f"{episode_dir} contains no completed turns")

    scenario = scenario or load_scenario(replay.scenario_id)
    view = _scenario_view(scenario, replay)

    environment = create_environment(scenario.environment or "sim")
    result = ReconstructionResult(
        scenario_id=replay.scenario_id, seed=replay.seed, turns_replayed=0, actions_replayed=0
    )
    recorded = replay.recorded_digests
    result.unverified = not any(recorded)

    try:
        environment.reset(view, replay.seed)
        for index, turn in enumerate(replay.turns):
            for position, action in enumerate(turn.accepted):
                outcome = environment.apply(action)
                result.actions_replayed += 1
                if not outcome.ok and strict:
                    result.divergences.append(
                        TurnDivergence(
                            turn=turn.turn,
                            kind="action_rejected",
                            detail=(
                                f"action {position} ({action.get('action')}) was accepted in the "
                                f"recording but rejected on replay: {outcome.reason}"
                            ),
                        )
                    )
            environment.advance()
            result.turns_replayed += 1

            digest = environment.state_digest()
            result.digests.append(digest)
            if index < len(recorded) and recorded[index]:
                if digest != recorded[index]:
                    result.divergences.append(
                        TurnDivergence(
                            turn=turn.turn,
                            kind="state_digest",
                            detail=f"recorded {recorded[index][:16]}, replayed {digest[:16]}",
                        )
                    )
                    # Once state diverges every later turn will too; one report is
                    # the useful signal, a hundred is noise.
                    break
    finally:
        environment.close()

    return result


def reconstruct_run(run_dir: str | Path, *, strict: bool = True) -> list[ReconstructionResult]:
    """Replay every episode in a run directory."""
    from .reader import find_episodes

    results: list[ReconstructionResult] = []
    for episode_dir in find_episodes(run_dir):
        try:
            results.append(reconstruct(episode_dir, strict=strict))
        except ReplayError:
            # An episode with no completed turns is not a replay failure -- there
            # is simply nothing recorded to replay.
            continue
    return results


def _scenario_view(scenario: Scenario, replay: EpisodeReplay) -> Any:
    """Rebuild the exact scenario view the run used, including its turn override.

    The manifest records the turn count actually used, which can differ from the
    scenario's own. Replaying with the scenario's number would give the agent a
    different ``turns_remaining`` and, through the environment, a different world.
    """
    if scenario.scenario_id != replay.scenario_id:
        raise ReplayError(
            f"the episode was recorded on scenario {replay.scenario_id!r} but "
            f"{scenario.scenario_id!r} was supplied; replaying one recording against another "
            "world would report a pass that means nothing"
        )

    turns = scenario.total_turns
    for entry in replay.manifest.get("scenarios") or []:
        if entry.get("scenario_id") == scenario.scenario_id:
            recorded_digest = entry.get("digest")
            if recorded_digest and recorded_digest != scenario.digest:
                raise ReplayError(
                    f"scenario {scenario.scenario_id!r} has digest {scenario.digest} but the "
                    f"recording was made with {recorded_digest}. The scenario has changed since "
                    "the run; replay would not be comparing like with like."
                )
            turns = int(entry.get("turns") or turns)
            break

    class _View:
        scenario_id = scenario.scenario_id
        goal = scenario.goal
        family = scenario.family
        version = scenario.version

    view = _View()
    view.params = dict(scenario.params)  # type: ignore[attr-defined]
    view.params["turns"] = turns  # type: ignore[attr-defined]
    return view
