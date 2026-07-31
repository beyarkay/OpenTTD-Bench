"""The benchmark runner: the episode loop, resume, and run-level orchestration.

The loop for one turn is deliberately linear and fully recorded:

1. observe the environment
2. render the prompt (state + memory + last turn's feedback)
3. call the provider, retrying only for unparseable output or transport errors
4. parse the response envelope
5. validate and execute each action through the three-stage validator
6. advance simulated time by one turn
7. snapshot metrics, write the six artefacts, append to the replay log
8. checkpoint: ask OpenTTD to save the world, and record the position in it

Resume works through OpenTTD's own savegames. This file previously said it could
not, on the grounds that savegames "are not portable" -- that was asserted rather
than measured, and it is wrong. Measured against 14.1: ``rcon save`` writes a
file, a server started with ``-g`` on it comes back at the same date with the
same company and money, and the GameScript bridge reloads with it and answers.

What resume does *not* claim is that a continued episode is byte-identical to an
uninterrupted one. It cannot be: the model is re-prompted, and models are not
deterministic. What the checkpoint guards protect is narrower and achievable --
that the world, scenario, harness, agent and provider on the far side of the seam
are the same ones as on the near side, so the two halves belong to one experiment.
A checkpoint failing any of those guards is discarded and the episode restarts.
"""

from __future__ import annotations

import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from ..env.openttd.adapter import OpenTTDEnvironment

from .. import metrics as metrics_module
from ..core.jsonio import read_json
from ..env import create_environment
from ..env.openttd.adapter import bridge_digest
from ..metrics.aggregate import HEADLINE_METRIC, aggregate_run
from ..metrics.episode import EpisodeData, TurnData
from ..prompts import PromptBuilder, TurnFeedback
from ..providers import create_provider
from ..providers.base import Completion, Message, Provider, ProviderError, Usage
from ..scenarios import Scenario, load_scenario, load_suite
from ..version import (
    BENCHMARK_VERSION,
    OPENTTD_PINNED_VERSION,
    PROTOCOL_VERSION,
    version_manifest,
)
from .artifacts import EpisodePaths, RunArtifacts
from .config import RunConfig
from .memory import AgentMemory, TurnMemory
from .parsing import ParsedResponse, parse_response, repair_instruction
from .validation import ActionValidator, describe_record

#: Signature of the optional progress callback.
ProgressFn = Callable[[str], None]


class RunnerError(RuntimeError):
    """Raised when a run cannot proceed."""


@dataclass
class EpisodeResult:
    """Outcome of one (scenario, seed) episode."""

    scenario_id: str
    seed: int
    episode: EpisodeData
    metrics: dict[str, float] = field(default_factory=dict)
    metric_errors: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "metrics": self.metrics,
            "metric_errors": self.metric_errors,
            "episode": self.episode.to_dict(),
        }


class BenchmarkRunner:
    """Executes a :class:`~benchmark.benchmark_runner.config.RunConfig`."""

    def __init__(self, config: RunConfig, *, progress: ProgressFn | None = None) -> None:
        self.config = config
        self.artifacts = RunArtifacts(config.output_path)
        self.prompts = PromptBuilder(config.agent.prompt_version)
        self.validator = ActionValidator(max_actions_per_turn=config.agent.max_actions_per_turn)
        self._progress = progress or (lambda message: None)
        self._provider: Provider | None = None
        #: The bridge digest this run started with; see :meth:`run_episode`.
        self._run_bridge_digest: str | None = None

    # ==================================================================
    # Provider
    # ==================================================================

    @property
    def provider(self) -> Provider:
        """The provider, created lazily and validated once."""
        if self._provider is None:
            provider = create_provider(
                self.config.provider.name,
                self.config.provider.model,
                **self.config.provider.options,
            )
            # Fail before any expensive work if the recorded inference parameters
            # cannot actually be honoured by this model.
            provider.validate_params(self.config.inference)
            self._provider = provider
        return self._provider

    # ==================================================================
    # Manifest
    # ==================================================================

    def build_manifest(self, scenarios: list[Scenario]) -> dict[str, Any]:
        """Everything needed to reproduce, audit or re-derive this run."""
        return {
            "run_id": self.config.run_id,
            "versions": version_manifest(),
            "config": self.config.to_dict(),
            "provider": self.provider.metadata(),
            "provider_config_digest": self.provider.config_digest(),
            "agent_config": self.config.agent.to_dict(),
            "prompt": {
                "version": self.config.agent.prompt_version,
                "template_digest": self.prompts.template_digest,
            },
            "environment": {
                "name": "openttd",
                "options": dict(self.config.environment_options),
                # The GameScript is re-read from the repository at the start of
                # every episode, so it is part of the environment and can change
                # underneath a run. Recorded here and checked per episode.
                "bridge_digest": bridge_digest(),
            },
            "scenarios": [
                {
                    "scenario_id": scenario.scenario_id,
                    "version": scenario.version,
                    "family": scenario.family,
                    "digest": scenario.digest,
                    "seeds": list(self._seeds_for(scenario)),
                    "turns": self._turns_for(scenario),
                }
                for scenario in scenarios
            ],
            "metric_catalogue": metrics_module.catalogue(),
            "headline_metric": HEADLINE_METRIC,
            "host": {
                # Recorded for cost and wall-time context only. Results must not
                # depend on any of it -- the determinism tests assert that.
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor() or "unknown",
            },
        }

    # ==================================================================
    # Run
    # ==================================================================

    def resolve_scenarios(self) -> list[Scenario]:
        if self.config.scenarios:
            return [load_scenario(scenario_id) for scenario_id in self.config.scenarios]
        return load_suite(self.config.suite)

    def _seeds_for(self, scenario: Scenario) -> tuple[int, ...]:
        return tuple(self.config.seeds) if self.config.seeds else scenario.seeds

    def _turns_for(self, scenario: Scenario) -> int:
        return self.config.max_turns or scenario.total_turns

    def run(self) -> dict[str, Any]:
        """Execute every scenario and seed, then write the summary and report."""
        scenarios = self.resolve_scenarios()
        if not scenarios:
            raise RunnerError("no scenarios selected")

        manifest = self.build_manifest(scenarios)
        self._check_manifest_compatibility(manifest)
        self.artifacts.write_manifest(manifest)

        started = time.monotonic()
        results: list[EpisodeResult] = []
        failures: dict[tuple[str, int], str] = {}

        total = sum(len(self._seeds_for(scenario)) for scenario in scenarios)
        done = 0
        for scenario in scenarios:
            for seed in self._seeds_for(scenario):
                done += 1
                label = f"[{done}/{total}] {scenario.scenario_id} seed {seed}"
                try:
                    result = self.run_episode(scenario, seed, label=label)
                except ProviderError as error:
                    # A provider failure is an infrastructure problem, not a model
                    # result: record it and keep going unless asked to stop.
                    failures[(scenario.scenario_id, seed)] = f"provider error: {error}"
                    self._progress(f"{label}: FAILED ({error})")
                    if self.config.fail_fast:
                        raise
                    continue
                except Exception as error:  # noqa: BLE001 - recorded, then re-raised if fail_fast
                    failures[(scenario.scenario_id, seed)] = f"{type(error).__name__}: {error}"
                    self._progress(f"{label}: FAILED ({type(error).__name__}: {error})")
                    if self.config.fail_fast:
                        raise
                    continue
                results.append(result)

        summary = self._build_summary(
            manifest, results, failures, wall_time=time.monotonic() - started
        )
        self.artifacts.write_summary(summary)
        self._write_report(summary)
        return summary

    def _check_manifest_compatibility(self, manifest: dict[str, Any]) -> None:
        """Refuse to mix incompatible results in one output directory.

        The run id already includes the config digest, so a genuinely different
        configuration lands elsewhere. This catches the remaining case: the same
        configuration under a *different benchmark or protocol version*, where the
        digest is unchanged but the results are not comparable.
        """
        existing = self.artifacts.read_manifest()
        if existing is None:
            return
        previous = existing.get("versions") or {}
        current = manifest["versions"]
        for key in ("benchmark_version", "protocol_version"):
            if previous.get(key) and previous[key] != current[key]:
                raise RunnerError(
                    f"{self.artifacts.root} holds results from {key} {previous[key]!r} but this "
                    f"build is {current[key]!r}. Use a different output directory, or delete "
                    "the old results: mixing them would misrepresent both."
                )

    # ==================================================================
    # Episode
    # ==================================================================

    def run_episode(self, scenario: Scenario, seed: int, *, label: str = "") -> EpisodeResult:
        """Run or resume one episode."""
        paths = self.artifacts.episode_paths(scenario.scenario_id, seed)
        paths.root.mkdir(parents=True, exist_ok=True)

        if paths.is_complete and self.config.resume:
            self._progress(f"{label}: already complete, skipping")
            return self._load_completed(paths)

        # The bridge is reinstalled from the repository every episode. If it
        # changed since the run started, the episodes before and after are
        # playing different games, and averaging them averages two experiments.
        current_bridge = bridge_digest()
        if self._run_bridge_digest is None:
            self._run_bridge_digest = current_bridge
        elif current_bridge != self._run_bridge_digest:
            raise RunnerError(
                "the GameScript bridge changed while this run was in progress "
                f"({self._run_bridge_digest} -> {current_bridge}). Episodes before "
                "and after the change played different games, so the run is not one "
                "experiment. Start it again."
            )

        total_turns = self._turns_for(scenario)
        memory = AgentMemory(
            mode=self.config.agent.memory_mode,
            budget_tokens=self.config.agent.memory_budget_tokens,
            recent_turns=self.config.agent.memory_recent_turns,
        )

        effective_scenario = _ScenarioView(scenario, total_turns)
        turn_records: list[TurnData] = []
        initial_financial: dict[str, Any] = {}

        checkpoint = self._usable_checkpoint(paths, scenario, total_turns)
        options = dict(self.config.environment_options)
        if checkpoint is not None:
            options["load_savegame"] = str(paths.savegame_file)
        environment = create_environment(**options)

        if checkpoint is None:
            # Start over: drop anything an interrupted attempt left behind, so the
            # recorded episode describes one run rather than the tail of another.
            if paths.replay_file.exists():
                paths.replay_file.unlink()
            self.artifacts.discard_turns_after(paths, 0)
            self.artifacts.clear_checkpoint(paths)
            resume_from = 0
        else:
            resume_from = int(checkpoint["turn"])
            # Turns after the checkpoint ran, but the world they made was never
            # saved, so they are re-played from the world that was.
            self.artifacts.discard_turns_after(paths, resume_from)
            self.artifacts.truncate_replay(paths, resume_from)
            turn_records = self._load_turn_records(paths, resume_from)
            initial_financial = dict(checkpoint.get("initial_financial") or {})
            memory.restore(checkpoint.get("memory") or {})
            self._progress(
                f"{label}: resuming from turn {resume_from} of {total_turns} "
                f"({checkpoint.get('date', '?')})"
            )

        environment.reset(effective_scenario, seed)
        if checkpoint is not None:
            environment.restore_turn(checkpoint)
        else:
            initial_financial = self._financial_snapshot(environment)

        episode_started = time.monotonic()
        feedback: TurnFeedback | None = (
            TurnFeedback.from_dict(checkpoint["feedback"])
            if checkpoint and checkpoint.get("feedback")
            else None
        )
        termination = "turn_limit"

        try:
            for turn_index in range(resume_from, total_turns):
                turn_number = turn_index + 1
                record, feedback, done, reason = self._run_turn(
                    environment=environment,
                    scenario=scenario,
                    paths=paths,
                    memory=memory,
                    turn_number=turn_number,
                    total_turns=total_turns,
                    feedback=feedback,
                )
                turn_records.append(record)
                if done:
                    termination = reason or "done"
                    self._progress(f"{label}: ended early at turn {turn_number} ({termination})")
                    break
                self._write_checkpoint(
                    environment=environment,
                    paths=paths,
                    scenario=scenario,
                    memory=memory,
                    feedback=feedback,
                    initial_financial=initial_financial,
                    total_turns=total_turns,
                )
        finally:
            environment.close()

        episode = EpisodeData(
            scenario_id=scenario.scenario_id,
            scenario_family=scenario.family,
            seed=seed,
            turns=tuple(turn_records),
            termination_reason=termination,
            initial_financial=initial_financial,
            scenario_params=dict(scenario.params),
            wall_time_seconds=round(time.monotonic() - episode_started, 3),
        )
        values, errors = metrics_module.compute_with_errors(episode)
        result = EpisodeResult(
            scenario_id=scenario.scenario_id,
            seed=seed,
            episode=episode,
            metrics=values,
            metric_errors=errors,
        )
        self.artifacts.write_episode(paths, result.to_dict())
        self._progress(
            f"{label}: done in {episode.turn_count} turns, "
            f"company value £{int(episode.final.company_value):,}"
        )
        return result

    # -- one turn ----------------------------------------------------------

    def _run_turn(
        self,
        *,
        environment: "OpenTTDEnvironment",
        scenario: Scenario,
        paths: EpisodePaths,
        memory: AgentMemory,
        turn_number: int,
        total_turns: int,
        feedback: TurnFeedback | None,
    ) -> tuple[TurnData, TurnFeedback, bool, str]:
        """Execute one turn and record everything about it."""
        observation = environment.observe()
        rendered = self.prompts.build(
            observation,
            total_turns=total_turns,
            goal=scenario.goal,
            feedback=feedback if self.config.agent.feedback_enabled else None,
            memory_text=memory.render(),
        )

        completion, parsed, calls = self._request_actions(rendered.messages)

        records = (
            self.validator.execute_turn(environment, observation, list(parsed.actions))
            if parsed.ok
            else []
        )
        report = environment.advance()

        turn = TurnData(
            turn=turn_number,
            date=environment.game_date,
            financial=self._financial_snapshot(environment),
            logistics=self._logistics_snapshot(environment),
            infrastructure=self._infrastructure_snapshot(environment),
            actions=tuple(record.to_dict() for record in records),
            events=tuple(report.event_records),
            plan_goals=parsed.plan_goals,
            plan_horizon=parsed.plan_horizon,
            notes=parsed.notes,
            thoughts=parsed.thoughts,
            usage=completion.usage.to_dict(),
            cost_usd=round(self.provider.cost(completion.usage), 8),
            latency_ms=completion.latency_ms,
            prompt_chars=len(rendered.as_text()),
            response_chars=len(completion.text),
            provider_calls=calls,
            parse_ok=parsed.ok,
            parse_error=parsed.error,
        )

        accepted_spend = sum(record.cost for record in records if record.accepted)
        memory.record(
            TurnMemory(
                turn=turn_number,
                date=turn.date,
                notes=parsed.notes,
                plan_goals=parsed.plan_goals,
                plan_horizon=parsed.plan_horizon,
                outcome=(
                    f"{len(turn.accepted_actions)}/{len(records)} actions accepted, "
                    f"spent £{accepted_spend:,}, "
                    f"cash £{int(turn.financial.get('cash', 0)):,}, "
                    f"value £{int(turn.company_value):,}"
                ),
            )
        )

        turn_metrics = self._turn_metrics(turn)
        self.artifacts.write_turn(
            paths,
            turn_number,
            state=observation,
            prompt=rendered.as_text(),
            response=completion.text,
            parsed_actions={
                "parsed": parsed.to_dict(),
                "validation": [record.to_dict() for record in records],
                "reasoning": completion.reasoning,
            },
            metrics=turn_metrics,
            turn_record=turn.to_dict(),
        )
        self.artifacts.append_replay(
            paths,
            {
                "turn": turn_number,
                "date": turn.date,
                "actions": [
                    record.action for record in records if record.accepted
                ],
                "rejected": [
                    {"action": record.action, "stage": record.stage, "errors": list(record.errors)}
                    for record in records
                    if not record.accepted
                ],
                # Reproducing a recorded episode would need a portable savegame,
                # which OpenTTD does not have. An empty digest says so; inventing
                # one nothing can check would be worse.
                "state_digest": "",
            },
        )

        next_feedback = TurnFeedback(
            action_results=tuple(describe_record(record) for record in records),
            events=tuple(report.events),
            parse_error="" if parsed.ok else parsed.error,
        )
        return turn, next_feedback, report.done, report.termination_reason

    def _request_actions(
        self, messages: tuple[Message, ...]
    ) -> tuple[Completion, ParsedResponse, int]:
        """Call the provider, retrying only for unparseable output.

        Retries carry a formatting-repair instruction and nothing else -- see
        :func:`benchmark.benchmark_runner.parsing.repair_instruction`. Retrying with
        strategy hints would make the harness a participant in the game.
        """
        conversation = list(messages)
        attempts = self.config.agent.parse_retries + 1
        completion: Completion | None = None
        parsed = ParsedResponse(ok=False, error="no attempt was made")

        for attempt in range(1, attempts + 1):
            completion = self._call_provider(conversation)
            parsed = parse_response(completion.text)
            if parsed.ok:
                return completion, parsed, attempt
            if attempt < attempts:
                conversation = conversation + [
                    Message("assistant", completion.text),
                    Message("user", repair_instruction(parsed.error)),
                ]

        assert completion is not None
        return completion, parsed, attempts

    def _call_provider(self, messages: list[Message]) -> Completion:
        """Call the provider, retrying transport-level failures."""
        attempts = max(1, self.config.agent.provider_retries)
        last: ProviderError | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self.provider.generate(messages, self.config.inference)
            except ProviderError as error:
                last = error
                retryable = getattr(error, "retryable", False)
                if not retryable or attempt == attempts:
                    raise
                self._progress(f"  provider error (attempt {attempt}/{attempts}): {error}")
        raise last or ProviderError("provider call failed with no recorded error")

    # -- snapshots ---------------------------------------------------------

    @staticmethod
    def _financial_snapshot(environment: "OpenTTDEnvironment") -> dict[str, Any]:
        return dict(environment.financial_snapshot())

    @staticmethod
    def _logistics_snapshot(environment: "OpenTTDEnvironment") -> dict[str, Any]:
        return dict(environment.logistics_snapshot())

    @staticmethod
    def _infrastructure_snapshot(environment: "OpenTTDEnvironment") -> dict[str, Any]:
        return dict(environment.infrastructure_snapshot())

    @staticmethod
    def _turn_metrics(turn: TurnData) -> dict[str, Any]:
        """The per-turn ``metrics.json`` payload.

        A cumulative snapshot rather than the full metric suite: full metrics are
        defined over a whole episode, and computing all of them every turn would
        multiply run time for numbers that are only meaningful at the end.
        """
        return {
            "turn": turn.turn,
            "date": turn.date,
            "financial": turn.financial,
            "logistics": turn.logistics,
            "infrastructure": turn.infrastructure,
            "actions_proposed": len(turn.actions),
            "actions_accepted": len(turn.accepted_actions),
            "actions_rejected": len(turn.rejected_actions),
            "usage": turn.usage,
            "cost_usd": turn.cost_usd,
            "latency_ms": turn.latency_ms,
        }

    # -- resume support ----------------------------------------------------

    def _write_checkpoint(
        self,
        *,
        environment: "OpenTTDEnvironment",
        paths: EpisodePaths,
        scenario: Scenario,
        memory: AgentMemory,
        feedback: TurnFeedback | None,
        initial_financial: dict[str, Any],
        total_turns: int,
    ) -> None:
        """Save the world and the position in it, after a completed turn.

        The savegame goes first and the JSON second, so a crash between them
        leaves a savegame with no checkpoint -- which reads as "no checkpoint" and
        restarts the episode, rather than as a position pointing into a world that
        was never written.

        The previous turn's feedback is part of the checkpoint because that block
        belongs to the *next* prompt. A resume that dropped it would send a prompt
        subtly different from the one an uninterrupted run sends, and a model given
        a different prompt may act differently -- which is exactly what resume must
        not change.

        A checkpoint that cannot be written is not fatal. Losing the ability to
        resume is worse than not having it, but it is far better than losing an
        episode that is otherwise running fine.
        """
        try:
            environment.save_to(paths.savegame_file)
        except Exception as error:
            self._progress(f"  checkpoint skipped: {error}")
            return

        state = environment.checkpoint_state()
        state.update(
            {
                "scenario_id": scenario.scenario_id,
                "scenario_digest": scenario.digest,
                "total_turns": total_turns,
                "benchmark_version": BENCHMARK_VERSION,
                "protocol_version": PROTOCOL_VERSION,
                "agent_config_digest": self.config.agent.digest,
                "provider_config_digest": self.provider.config_digest(),
                "initial_financial": dict(initial_financial),
                "memory": memory.snapshot(),
                "feedback": feedback.to_dict() if feedback else None,
            }
        )
        self.artifacts.write_checkpoint(paths, state)

    #: Checkpoint fields that must match this run for a resume to be honest.
    #: Each one, if it differed, would blend two experiments into one recorded
    #: result: a changed world, a changed harness, a changed agent or a changed
    #: model are all reasons the second half would not belong with the first.
    _CHECKPOINT_GUARDS: tuple[tuple[str, str], ...] = (
        ("scenario_digest", "the scenario's parameters changed"),
        ("benchmark_version", "the benchmark version changed"),
        ("protocol_version", "the protocol version changed"),
        ("agent_config_digest", "the agent configuration changed"),
        ("provider_config_digest", "the provider configuration changed"),
        ("openttd_version", "the pinned OpenTTD version changed"),
    )

    def _usable_checkpoint(
        self, paths: EpisodePaths, scenario: Scenario, total_turns: int
    ) -> dict[str, Any] | None:
        """A checkpoint this run may legitimately continue from, or None.

        Every guard here is a reason the recorded episode would otherwise be two
        different experiments stitched together at the seam.
        """
        if not self.config.resume:
            return None
        checkpoint = self.artifacts.read_checkpoint(paths)
        if checkpoint is None:
            return None

        current = {
            "scenario_digest": scenario.digest,
            "benchmark_version": BENCHMARK_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "agent_config_digest": self.config.agent.digest,
            "provider_config_digest": self.provider.config_digest(),
            "openttd_version": OPENTTD_PINNED_VERSION,
        }
        for key, reason in self._CHECKPOINT_GUARDS:
            if checkpoint.get(key) != current[key]:
                self._progress(f"  discarding checkpoint: {reason}")
                self.artifacts.clear_checkpoint(paths)
                return None

        turn = int(checkpoint.get("turn", 0))
        if not 0 < turn < total_turns:
            # Zero has nothing to resume; at or beyond the limit the episode was
            # already over and the run should be recomputing its result, not
            # playing on past the horizon the agent was told about.
            self.artifacts.clear_checkpoint(paths)
            return None
        if int(checkpoint.get("total_turns", total_turns)) != total_turns:
            self._progress("  discarding checkpoint: the turn limit changed")
            self.artifacts.clear_checkpoint(paths)
            return None
        # The recorded turns have to reach the checkpoint, or there is no
        # transcript position to pair the saved world with.
        if self.artifacts.completed_turns(paths) < turn:
            self._progress("  discarding checkpoint: its turn artefacts are missing")
            self.artifacts.clear_checkpoint(paths)
            return None
        return checkpoint

    def _load_turn_records(self, paths: EpisodePaths, turns: int) -> list[TurnData]:
        records: list[TurnData] = []
        for turn in range(1, turns + 1):
            path = paths.turn_dir(turn) / "turn.json"
            if not path.exists():
                break
            records.append(TurnData.from_dict(read_json(path)))
        return records

    def _load_completed(self, paths: EpisodePaths) -> EpisodeResult:
        data = read_json(paths.episode_file)
        return EpisodeResult(
            scenario_id=data["scenario_id"],
            seed=data["seed"],
            episode=EpisodeData.from_dict(data["episode"]),
            metrics=dict(data.get("metrics") or {}),
            metric_errors=dict(data.get("metric_errors") or {}),
        )

    # -- summary and report ------------------------------------------------

    def _build_summary(
        self,
        manifest: dict[str, Any],
        results: list[EpisodeResult],
        failures: dict[tuple[str, int], str],
        *,
        wall_time: float,
    ) -> dict[str, Any]:
        aggregate = aggregate_run(
            [(result.episode, result.metrics) for result in results], failures=failures
        )
        total_usage = Usage()
        total_cost = 0.0
        for result in results:
            for turn in result.episode.turns:
                total_usage = total_usage + Usage(
                    input_tokens=int(turn.usage.get("input_tokens", 0)),
                    output_tokens=int(turn.usage.get("output_tokens", 0)),
                    reasoning_tokens=int(turn.usage.get("reasoning_tokens", 0)),
                    cached_input_tokens=int(turn.usage.get("cached_input_tokens", 0)),
                )
                total_cost += turn.cost_usd

        return {
            "run_id": self.config.run_id,
            "manifest": manifest,
            "wall_time_seconds": round(wall_time, 3),
            "episode_count": len(results),
            "failed_episode_count": len(failures),
            "failures": [
                {"scenario_id": scenario_id, "seed": seed, "reason": reason}
                for (scenario_id, seed), reason in sorted(failures.items())
            ],
            "usage": total_usage.to_dict(),
            "cost_usd": round(total_cost, 6),
            "aggregate": aggregate.to_dict(),
            "episodes": [
                {
                    "scenario_id": result.scenario_id,
                    "seed": result.seed,
                    "termination_reason": result.episode.termination_reason,
                    "turns": result.episode.turn_count,
                    "company_value": result.episode.final.company_value,
                    "metrics": result.metrics,
                    "series": _turn_series(result.episode),
                }
                for result in results
            ],
        }

    def _write_report(self, summary: dict[str, Any]) -> None:
        """Render the static HTML report next to the machine-readable summary."""
        try:
            from ..dashboard.report import render_run_report

            self.artifacts.report_file.write_text(
                render_run_report(summary), encoding="utf-8"
            )
        except Exception as error:  # noqa: BLE001
            # A reporting failure must never destroy an expensive run's data. The
            # JSON summary is already written and is the authoritative artefact.
            self._progress(f"report generation failed ({type(error).__name__}: {error})")

    def close(self) -> None:
        if self._provider is not None:
            self._provider.close()


#: Per-turn series carried in the run summary, as
#: ``name -> (snapshot, key)`` where snapshot is the ``TurnData`` attribute.
#: Kept to what actually moves over an episode, because every entry is stored
#: for every turn of every episode.
_SERIES_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("cash", "financial", "cash"),
    ("company_value", "financial", "company_value"),
    ("net_worth", "financial", "net_worth"),
    ("loan", "financial", "loan"),
    ("revenue", "financial", "revenue"),
    ("costs", "financial", "costs"),
    ("profit", "financial", "profit"),
    ("vehicles", "logistics", "vehicles"),
    ("idle_vehicles", "logistics", "idle_vehicles"),
    ("units_delivered", "logistics", "units_delivered"),
    ("cargo_waiting", "logistics", "cargo_waiting"),
    ("towns_served", "logistics", "towns_served"),
    ("industries_connected", "logistics", "industries_connected"),
    ("stations", "infrastructure", "stations"),
    ("depots", "infrastructure", "depots"),
    ("road_tiles", "infrastructure", "road_tiles"),
    ("rail_tiles", "infrastructure", "rail_tiles"),
)


def _turn_series(episode: EpisodeData) -> dict[str, list[float]]:
    """Per-turn values for the report's time-series charts.

    Stored in the run summary rather than recomputed from the turn directories,
    so a report can be re-rendered from the summary alone -- which is what makes
    the summary the machine-readable artefact it claims to be.
    """
    series: dict[str, list[float]] = {name: [] for name, _, _ in _SERIES_FIELDS}
    series["turn"] = []
    series["actions_proposed"] = []
    series["actions_rejected"] = []

    for turn in episode.turns:
        series["turn"].append(float(turn.turn))
        for name, snapshot, key in _SERIES_FIELDS:
            values = getattr(turn, snapshot, None) or {}
            series[name].append(float(values.get(key, 0) or 0))
        series["actions_proposed"].append(float(len(turn.actions)))
        series["actions_rejected"].append(
            float(sum(1 for record in turn.actions if not record.get("accepted")))
        )
    return series


class _ScenarioView:
    """A scenario with the run's turn override applied.

    The environment reads ``params["turns"]``, so an override has to be visible
    there rather than only in the runner's loop bound -- otherwise the environment
    would report ``turns_remaining`` from the scenario's own length and the agent
    would be told the wrong horizon.
    """

    def __init__(self, scenario: Scenario, total_turns: int) -> None:
        self.scenario_id = scenario.scenario_id
        self.goal = scenario.goal
        self.family = scenario.family
        self.version = scenario.version
        self.params = dict(scenario.params)
        self.params["turns"] = total_turns


__all__ = ["BenchmarkRunner", "EpisodeResult", "RunnerError"]
