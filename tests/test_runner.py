"""End-to-end runner behaviour: artefacts, resume, and the manifest.

These run real episodes with a scripted provider, so they exercise the whole
pipeline -- observe, prompt, parse, validate, execute, advance, record -- without
touching a network. The three acceptance criteria under test are:

* every turn records state, prompt, response, parsed actions, validation results
  and metrics (criterion 3);
* an interrupted run resumes without invalidating determinism (criterion 8);
* the run produces a static HTML report and machine-readable JSON (criterion 7).
"""

from __future__ import annotations

import json

import pytest

from benchmark.benchmark_runner.config import AgentConfig, ProviderConfig, RunConfig
from benchmark.benchmark_runner.parsing import repair_instruction
from benchmark.benchmark_runner.runner import BenchmarkRunner
from benchmark.core.jsonio import read_json, read_jsonl, write_json
from benchmark.providers.base import InferenceParams, ProviderError, ProviderRequestError
from benchmark.providers.scripted import MockProvider
from benchmark.scenarios import load_scenario
from benchmark.version import BENCHMARK_VERSION, PROTOCOL_VERSION

#: A script that builds something, misbehaves once, and then idles. The invalid
#: action is deliberate: the recorded rejection is part of what is being tested.
SCRIPT = [
    json.dumps(
        {
            "thoughts": "take a loan and start a truck route",
            "plan": {"horizon_turns": 10, "goals": ["coal route"]},
            "actions": [
                {"action": "TakeLoan", "amount": 100_000},
                {"action": "Nonsense", "why": "not a real action"},
            ],
        }
    ),
    "I am not going to reply with JSON this turn.",
    json.dumps({"thoughts": "hold", "actions": [{"action": "SkipTurn"}]}),
]


#: First line of the parse-repair follow-up, used to tell a retry from a new turn.
_REPAIR_MARKER = repair_instruction("x").split("\n", 1)[0]


#: For resume tests: one reply, repeated. A multi-entry script would make the
#: model's answer depend on how many calls it had served, so a resumed run --
#: whose provider starts fresh -- would legitimately diverge, and the test would
#: be measuring the mock rather than the resume logic.
STEADY_SCRIPT = [
    json.dumps(
        {
            "thoughts": "hold position",
            "plan": {"horizon_turns": 6, "goals": ["stay solvent"]},
            "actions": [{"action": "SkipTurn"}],
        }
    )
]


def make_config(
    tmp_path, *, turns: int = 4, seeds=(0,), script=None, **agent_options
) -> RunConfig:
    return RunConfig(
        run_name="test",
        provider=ProviderConfig(
            name="mock",
            model="mock-1",
            options={"responses": list(script or SCRIPT), "repeat_last": True},
        ),
        inference=InferenceParams(thinking="none"),
        agent=AgentConfig(parse_retries=1, **agent_options),
        scenarios=("startup_classic",),
        seeds=tuple(seeds),
        max_turns=turns,
        output_dir=str(tmp_path),
    )


@pytest.fixture
def run(tmp_path):
    runner = BenchmarkRunner(make_config(tmp_path))
    summary = runner.run()
    runner.close()
    return runner, summary


class TestArtefacts:
    def test_every_turn_records_all_six_artefacts(self, run, tmp_path):
        runner, _ = run
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        turn_dirs = sorted(paths.turns_dir.iterdir())
        assert len(turn_dirs) == 4
        for turn_dir in turn_dirs:
            present = {path.name for path in turn_dir.iterdir()}
            assert present >= {
                "state.json",
                "prompt.txt",
                "response.txt",
                "parsed_actions.json",
                "metrics.json",
                "turn.json",
            }, turn_dir

    def test_the_recorded_prompt_is_the_prompt_that_was_sent(self, run, tmp_path):
        runner, _ = run
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        prompt = (paths.turn_dir(1) / "prompt.txt").read_text(encoding="utf-8")
        sent = runner.provider.calls[0]
        assert all(message.content in prompt for message in sent)

    def test_the_recorded_response_is_verbatim(self, run):
        runner, _ = run
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        assert (paths.turn_dir(1) / "response.txt").read_text(encoding="utf-8") == SCRIPT[0]

    def test_rejections_are_recorded_with_their_reasons(self, run):
        runner, _ = run
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        parsed = read_json(paths.turn_dir(1) / "parsed_actions.json")
        assert parsed["parsed"]["ok"] is True
        records = parsed["validation"]
        assert [record["accepted"] for record in records] == [True, False]
        assert records[1]["errors"], "a rejection with no explanation teaches nothing"
        assert records[1]["stage"] == "schema"
        assert "Nonsense" in records[1]["errors"][0]

    def test_an_unparseable_reply_is_retried_and_the_retry_is_counted(self, run):
        runner, _ = run
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        turn = read_json(paths.turn_dir(2) / "turn.json")
        # Turn 2's first reply was prose; the repair retry produced valid JSON.
        assert turn["parse_ok"] is True
        assert turn["provider_calls"] == 2

    def test_a_turn_nobody_could_parse_is_recorded_and_the_episode_continues(
        self, tmp_path
    ):
        config = make_config(tmp_path, turns=3)
        config.provider.options["responses"] = ["not json", "still not json"]
        runner = BenchmarkRunner(config)
        result = runner.run_episode(load_scenario("startup_classic"), 0)
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        runner.close()

        turn = read_json(paths.turn_dir(1) / "turn.json")
        assert turn["parse_ok"] is False
        assert turn["parse_error"]
        assert read_json(paths.turn_dir(1) / "parsed_actions.json")["validation"] == []
        # Every turn still ran: an unusable reply costs a turn, not the episode.
        assert result.episode.turn_count == 3

    def test_the_state_artefact_is_the_full_observation(self, run):
        runner, _ = run
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        state = read_json(paths.turn_dir(1) / "state.json")
        assert state["protocol_version"] == PROTOCOL_VERSION
        assert state["map"]["terrain"]
        assert "cash" in state

    def test_the_replay_log_has_one_line_per_turn(self, run):
        runner, _ = run
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        records = read_jsonl(paths.replay_file)
        assert len(records) == 4
        assert [record["turn"] for record in records] == [1, 2, 3, 4]
        assert records[0]["state_digest"]

    def test_the_run_writes_both_a_report_and_machine_readable_json(self, run):
        runner, summary = run
        assert (runner.artifacts.root / "run_summary.json").exists()
        report = (runner.artifacts.root / "report.html").read_text(encoding="utf-8")
        assert "<!doctype html>" in report.lower()
        assert summary["aggregate"]["episode_count"] == 1


class TestManifest:
    def test_the_manifest_pins_everything_needed_to_reproduce(self, run):
        runner, _ = run
        manifest = read_json(runner.artifacts.root / "manifest.json")
        versions = manifest["versions"]
        assert versions["benchmark_version"] == BENCHMARK_VERSION
        assert versions["protocol_version"] == PROTOCOL_VERSION
        assert versions["sim_version"]
        assert versions["openttd_pinned_version"]
        assert manifest["provider_config_digest"]
        assert manifest["agent_config"]["digest"]
        assert manifest["prompt"]["template_digest"]
        assert manifest["config"]["digest"]
        assert [entry["digest"] for entry in manifest["scenarios"]]
        assert manifest["composite_score"]["version"] == "CompositeScore-v1"
        assert manifest["host"]["python"]
        assert manifest["metric_catalogue"]

    def test_the_agent_configuration_is_reported_alongside_the_result(self, run):
        """Model capability and agent scaffolding can only be told apart if the
        scaffolding is recorded too."""
        runner, summary = run
        manifest = read_json(runner.artifacts.root / "manifest.json")
        agent = manifest["agent_config"]
        assert agent["memory_mode"]
        assert agent["prompt_version"]
        assert agent["memory_budget_tokens"]
        assert agent["digest"] == runner.config.agent.digest
        assert summary["manifest"]["agent_config"]["digest"] == agent["digest"]

    def test_changing_the_agent_config_changes_the_digest_and_directory(self, tmp_path):
        stateful = make_config(tmp_path)
        stateless = make_config(tmp_path, memory_mode="stateless")
        assert stateful.agent.digest != stateless.agent.digest
        assert stateful.run_id != stateless.run_id

    def test_the_run_directory_is_derived_from_configuration_not_time(self, tmp_path):
        first = make_config(tmp_path).run_id
        second = make_config(tmp_path).run_id
        assert first == second


class CrashingProvider(MockProvider):
    """A mock that dies partway through, the way a real outage would.

    Interrupting an episode for real is the only honest way to test resume: a
    checkpoint written by a *completed* episode is deleted on completion, so
    reconstructing the situation by hand would be testing the test.
    """

    def __init__(self, model: str = "mock-1", *, crash_after: int = 3, **options) -> None:
        super().__init__(model, **options)
        self.crash_after = crash_after
        self.turns_seen = 0

    def generate(self, messages, params):
        # Counted in turns, not calls: a parse-repair retry is a second call
        # within the same turn, and crashing by call count would make the
        # interruption point depend on the script's formatting mistakes.
        if not messages[-1].content.startswith(_REPAIR_MARKER):
            self.turns_seen += 1
        if self.turns_seen > self.crash_after:
            raise ProviderRequestError("simulated outage", status=500, retryable=False)
        return super().generate(messages, params)


def interrupt_episode(tmp_path, *, turns: int, crash_after: int, script=None) -> None:
    """Start (or continue) an episode and let it die after ``crash_after`` turns."""
    config = make_config(tmp_path, turns=turns, script=script)
    runner = BenchmarkRunner(config)
    runner._provider = CrashingProvider(
        "mock-1",
        crash_after=crash_after,
        responses=list(config.provider.options["responses"]),
        repeat_last=True,
    )
    with pytest.raises(ProviderError):
        runner.run_episode(load_scenario("startup_classic"), 0)
    runner.close()


class TestResume:
    def test_an_interrupted_episode_leaves_a_usable_checkpoint(self, tmp_path):
        interrupt_episode(tmp_path, turns=6, crash_after=3)
        runner = BenchmarkRunner(make_config(tmp_path, turns=6))
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        runner.close()

        assert not paths.is_complete
        checkpoint = read_json(paths.checkpoint_file)
        assert checkpoint["turns_completed"] == 3
        assert checkpoint["environment"]["turn"] == 3

    def test_a_resumed_episode_matches_one_that_ran_straight_through(self, tmp_path):
        """Acceptance criterion 8, stated as an equality rather than a hope."""
        straight = BenchmarkRunner(
            make_config(tmp_path / "straight", turns=6, script=STEADY_SCRIPT)
        )
        reference = straight.run_episode(load_scenario("startup_classic"), 0)
        straight.close()

        interrupt_episode(
            tmp_path / "resumed", turns=6, crash_after=3, script=STEADY_SCRIPT
        )
        resumed_runner = BenchmarkRunner(
            make_config(tmp_path / "resumed", turns=6, script=STEADY_SCRIPT)
        )
        resumed = resumed_runner.run_episode(load_scenario("startup_classic"), 0)
        resumed_runner.close()

        assert resumed.resumed_from_turn == 3
        assert resumed.episode.turn_count == reference.episode.turn_count
        assert resumed.metrics == reference.metrics
        assert resumed.composite["score"] == reference.composite["score"]

    def test_the_replayed_digests_match_turn_for_turn(self, tmp_path):
        """Equal metrics could hide a diverged world; equal digests cannot."""
        straight = BenchmarkRunner(
            make_config(tmp_path / "straight", turns=6, script=STEADY_SCRIPT)
        )
        straight.run_episode(load_scenario("startup_classic"), 0)
        straight_paths = straight.artifacts.episode_paths("startup_classic", 0)
        straight.close()

        interrupt_episode(
            tmp_path / "resumed", turns=6, crash_after=3, script=STEADY_SCRIPT
        )
        resumed_runner = BenchmarkRunner(
            make_config(tmp_path / "resumed", turns=6, script=STEADY_SCRIPT)
        )
        resumed_runner.run_episode(load_scenario("startup_classic"), 0)
        resumed_paths = resumed_runner.artifacts.episode_paths("startup_classic", 0)
        resumed_runner.close()

        expected = [record["state_digest"] for record in read_jsonl(straight_paths.replay_file)]
        actual = [record["state_digest"] for record in read_jsonl(resumed_paths.replay_file)]
        assert len(actual) == 6
        assert actual == expected

    def test_a_completed_episode_is_not_rerun(self, tmp_path):
        config = make_config(tmp_path, turns=3)
        first = BenchmarkRunner(config)
        first.run_episode(load_scenario("startup_classic"), 0)
        first.close()

        second = BenchmarkRunner(config)
        second.run_episode(load_scenario("startup_classic"), 0)
        assert second.provider.calls == [], "a complete episode was re-run"
        second.close()

    def test_a_checkpoint_from_a_different_agent_config_is_refused(self, tmp_path):
        """Resuming across a scaffolding change would silently mix two agents."""
        interrupt_episode(tmp_path, turns=6, crash_after=3)
        original = BenchmarkRunner(make_config(tmp_path, turns=6))
        checkpoint = read_json(
            original.artifacts.episode_paths("startup_classic", 0).checkpoint_file
        )
        original.close()

        scenario = load_scenario("startup_classic")
        other = BenchmarkRunner(make_config(tmp_path, turns=6, memory_mode="stateless"))
        assert not other._checkpoint_is_usable(checkpoint, scenario)
        other.close()

    def test_a_checkpoint_from_a_different_scenario_is_refused(self, tmp_path):
        interrupt_episode(tmp_path, turns=6, crash_after=3)
        runner = BenchmarkRunner(make_config(tmp_path, turns=6))
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        checkpoint = read_json(paths.checkpoint_file)
        assert runner._checkpoint_is_usable(checkpoint, load_scenario("startup_classic"))
        assert not runner._checkpoint_is_usable(checkpoint, load_scenario("startup_lean"))
        runner.close()

    def test_a_corrupt_checkpoint_restarts_rather_than_resuming(self, tmp_path):
        interrupt_episode(tmp_path, turns=4, crash_after=2)
        runner = BenchmarkRunner(make_config(tmp_path, turns=4))
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        paths.checkpoint_file.write_text("{ this is not json", encoding="utf-8")

        result = runner.run_episode(load_scenario("startup_classic"), 0)
        runner.close()
        assert result.resumed_from_turn == 0
        assert result.episode.turn_count == 4

    def test_a_checkpoint_ahead_of_the_artefacts_is_refused(self, tmp_path):
        """The snapshot describes the turn it was taken at, so it cannot be paired
        with an earlier transcript. Restarting is the only safe answer."""
        interrupt_episode(tmp_path, turns=6, crash_after=4)
        runner = BenchmarkRunner(make_config(tmp_path, turns=6))
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        (paths.turn_dir(4) / "turn.json").unlink()

        result = runner.run_episode(load_scenario("startup_classic"), 0)
        runner.close()
        assert result.resumed_from_turn == 0
        assert result.episode.turn_count == 6

    def test_a_turn_recorded_after_the_checkpoint_is_discarded(self, tmp_path):
        """A turn that ran but was never checkpointed must be redone.

        Faithfully staged rather than hand-edited: interrupt after two turns, keep
        that checkpoint, let a third turn run, then put the two-turn checkpoint
        back. That is exactly the on-disk state left by a crash between a turn's
        artefacts and its checkpoint, since ``turn.json`` is written first.
        """
        interrupt_episode(tmp_path, turns=6, crash_after=2, script=STEADY_SCRIPT)
        runner = BenchmarkRunner(make_config(tmp_path, turns=6, script=STEADY_SCRIPT))
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        two_turn_checkpoint = paths.checkpoint_file.read_bytes()
        runner.close()

        # ``crash_after`` counts the turns *this* provider serves, and the resumed
        # attempt starts at turn 3, so one more turn lands on disk.
        interrupt_episode(tmp_path, turns=6, crash_after=1, script=STEADY_SCRIPT)
        runner = BenchmarkRunner(make_config(tmp_path, turns=6, script=STEADY_SCRIPT))
        assert runner.artifacts.completed_turns(paths) == 3
        paths.checkpoint_file.write_bytes(two_turn_checkpoint)

        result = runner.run_episode(load_scenario("startup_classic"), 0)
        runner.close()
        assert result.resumed_from_turn == 2
        assert result.episode.turn_count == 6
        assert len(read_jsonl(paths.replay_file)) == 6

    def test_a_checkpoint_whose_world_disagrees_with_its_turn_count_is_refused(
        self, tmp_path
    ):
        """Nothing downstream could detect this, so it has to be caught here."""
        interrupt_episode(tmp_path, turns=6, crash_after=3)
        runner = BenchmarkRunner(make_config(tmp_path, turns=6))
        paths = runner.artifacts.episode_paths("startup_classic", 0)
        checkpoint = read_json(paths.checkpoint_file)
        checkpoint["turns_completed"] = 2
        assert not runner._checkpoint_is_usable(checkpoint, load_scenario("startup_classic"))
        runner.close()


class TestMultipleSeeds:
    def test_seeds_produce_different_episodes_and_an_aggregate(self, tmp_path):
        runner = BenchmarkRunner(make_config(tmp_path, turns=3, seeds=(0, 1, 2)))
        summary = runner.run()
        runner.close()

        aggregate = summary["aggregate"]
        assert aggregate["episode_count"] == 3
        composite = aggregate["overall_composite"]
        assert composite["n"] == 3
        assert not composite["single_seed_warning"]

    def test_a_single_seed_summary_carries_its_warning(self, run):
        _, summary = run
        assert summary["aggregate"]["overall_composite"]["single_seed_warning"]
