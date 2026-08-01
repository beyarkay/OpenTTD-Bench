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
from dataclasses import replace

import pytest

from benchmark.benchmark_runner.config import AgentConfig, ProviderConfig, RunConfig
from benchmark.benchmark_runner.parsing import repair_instruction
from benchmark.benchmark_runner.runner import BenchmarkRunner, RunnerError
from benchmark.core.jsonio import read_json, read_jsonl, write_json
from benchmark.providers.base import InferenceParams, ProviderError, ProviderRequestError
from benchmark.providers.scripted import MockProvider
from benchmark.scenarios import load_scenario
from stub_environment import StubEnvironment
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
        scenarios=("default",),
        seeds=tuple(seeds),
        max_turns=turns,
        output_dir=str(tmp_path),
    )


@pytest.fixture(autouse=True)
def _stub_environment(monkeypatch):
    """Harness tests exercise the runner, not the game."""
    import benchmark.benchmark_runner.runner as runner_module

    monkeypatch.setattr(
        runner_module, "create_environment", lambda **options: StubEnvironment(**options)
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
        paths = runner.artifacts.episode_paths("default", 0)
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
        paths = runner.artifacts.episode_paths("default", 0)
        prompt = (paths.turn_dir(1) / "prompt.txt").read_text(encoding="utf-8")
        sent = runner.provider.calls[0]
        assert all(message.content in prompt for message in sent)

    def test_the_recorded_response_is_verbatim(self, run):
        runner, _ = run
        paths = runner.artifacts.episode_paths("default", 0)
        assert (paths.turn_dir(1) / "response.txt").read_text(encoding="utf-8") == SCRIPT[0]

    def test_rejections_are_recorded_with_their_reasons(self, run):
        runner, _ = run
        paths = runner.artifacts.episode_paths("default", 0)
        parsed = read_json(paths.turn_dir(1) / "parsed_actions.json")
        assert parsed["parsed"]["ok"] is True
        records = parsed["validation"]
        assert [record["accepted"] for record in records] == [True, False]
        assert records[1]["errors"], "a rejection with no explanation teaches nothing"
        assert records[1]["stage"] == "schema"
        assert "Nonsense" in records[1]["errors"][0]

    def test_an_unparseable_reply_is_retried_and_the_retry_is_counted(self, run):
        runner, _ = run
        paths = runner.artifacts.episode_paths("default", 0)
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
        result = runner.run_episode(load_scenario("default"), 0)
        paths = runner.artifacts.episode_paths("default", 0)
        runner.close()

        turn = read_json(paths.turn_dir(1) / "turn.json")
        assert turn["parse_ok"] is False
        assert turn["parse_error"]
        assert read_json(paths.turn_dir(1) / "parsed_actions.json")["validation"] == []
        # Every turn still ran: an unusable reply costs a turn, not the episode.
        assert result.episode.turn_count == 3

    def test_the_state_artefact_is_the_full_observation(self, run):
        runner, _ = run
        paths = runner.artifacts.episode_paths("default", 0)
        state = read_json(paths.turn_dir(1) / "state.json")
        assert state["protocol_version"] == PROTOCOL_VERSION
        assert state["map"]["terrain"]
        assert "cash" in state

    def test_the_replay_log_has_one_line_per_turn(self, run):
        runner, _ = run
        paths = runner.artifacts.episode_paths("default", 0)
        records = read_jsonl(paths.replay_file)
        assert len(records) == 4
        assert [record["turn"] for record in records] == [1, 2, 3, 4]
        # No state digest: reproducing a recorded episode would need a portable
        # savegame, and OpenTTD has none.
        assert "state_digest" in records[0]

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
        assert versions["openttd_pinned_version"]
        assert manifest["provider_config_digest"]
        assert manifest["agent_config"]["digest"]
        assert manifest["prompt"]["template_digest"]
        assert manifest["config"]["digest"]
        assert [entry["digest"] for entry in manifest["scenarios"]]
        assert manifest["headline_metric"] == "financial.company_value"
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




class TestMultipleSeeds:
    def test_seeds_produce_different_episodes_and_an_aggregate(self, tmp_path):
        runner = BenchmarkRunner(make_config(tmp_path, turns=3, seeds=(0, 1, 2)))
        summary = runner.run()
        runner.close()

        aggregate = summary["aggregate"]
        assert aggregate["episode_count"] == 3
        headline = aggregate["overall_headline"]
        assert headline["n"] == 3
        assert not headline["single_seed_warning"]

    def test_a_single_seed_summary_carries_its_warning(self, run):
        _, summary = run
        assert summary["aggregate"]["overall_headline"]["single_seed_warning"]


class TestResume:
    """An interrupted episode continues from OpenTTD's savegame.

    These use the stub, which stands in for the game's ``save``/``-g`` pair. The
    real thing is covered by the live test in ``test_openttd.py``; what is under
    test here is the runner's half of the contract -- what it writes, what it
    refuses to continue from, and where it picks up.
    """

    def _interrupted(self, tmp_path, *, at_turn: int = 2, turns: int = 4):
        """Run an episode and stop it partway, leaving a checkpoint behind."""
        config = make_config(tmp_path, turns=turns)
        runner = BenchmarkRunner(config)
        paths = runner.artifacts.episode_paths("default", 0)

        stop = RuntimeError("interrupted")
        original = runner._run_turn

        def failing(**kwargs):
            if kwargs["turn_number"] > at_turn:
                raise stop
            return original(**kwargs)

        runner._run_turn = failing
        with pytest.raises(RuntimeError):
            runner.run_episode(load_scenario("default"), 0)
        runner.close()
        return config, paths

    def test_an_interrupted_episode_leaves_a_savegame_and_a_position(self, tmp_path):
        _, paths = self._interrupted(tmp_path)
        assert paths.savegame_file.exists(), "no savegame was written"
        assert paths.checkpoint_file.exists(), "no checkpoint position was written"
        assert read_json(paths.checkpoint_file)["turn"] == 2

    def test_resuming_continues_from_the_checkpoint_rather_than_the_start(self, tmp_path):
        config, paths = self._interrupted(tmp_path)
        messages = []
        runner = BenchmarkRunner(config, progress=messages.append)
        result = runner.run_episode(load_scenario("default"), 0)
        runner.close()

        assert any("resuming from turn 2" in message for message in messages), messages
        # The episode is whole: the turns before the interruption are carried
        # forward rather than replayed, and the ones after it are played.
        assert result.episode.turn_count == 4
        assert [turn.turn for turn in result.episode.turns] == [1, 2, 3, 4]

    def test_something_can_watch_a_run_turn_by_turn(self, tmp_path):
        """A comparison page rebuilt only when a run ends describes a run that has
        already finished. The hook lets a caller keep one current, without the
        runner needing to know what it is keeping current."""
        seen: list[int] = []
        runner = BenchmarkRunner(
            make_config(tmp_path, turns=3), after_turn=lambda: seen.append(1)
        )
        runner.run_episode(load_scenario("default"), 0)
        runner.close()
        assert len(seen) == 3, "the hook should fire once a turn"

    def test_a_failing_watcher_does_not_fail_the_run(self, tmp_path):
        """Watching a run must never be able to break it."""

        def explode() -> None:
            raise RuntimeError("the page blew up")

        messages: list[str] = []
        runner = BenchmarkRunner(
            make_config(tmp_path, turns=2), progress=messages.append, after_turn=explode
        )
        result = runner.run_episode(load_scenario("default"), 0)
        runner.close()
        assert result.episode.turn_count == 2
        assert any("the page blew up" in message for message in messages), messages

    def test_a_finished_episode_clears_its_checkpoint(self, tmp_path):
        config, paths = self._interrupted(tmp_path)
        runner = BenchmarkRunner(config)
        runner.run_episode(load_scenario("default"), 0)
        runner.close()
        assert not paths.checkpoint_file.exists()
        assert not paths.savegame_file.exists(), "a finished episode kept its savegame"

    def test_a_checkpoint_without_its_savegame_is_not_resumed(self, tmp_path):
        """The pair is written savegame-first, so JSON alone means a torn write."""
        config, paths = self._interrupted(tmp_path)
        paths.savegame_file.unlink()
        messages = []
        runner = BenchmarkRunner(config, progress=messages.append)
        result = runner.run_episode(load_scenario("default"), 0)
        runner.close()
        assert not any("resuming" in message for message in messages)
        assert result.episode.turn_count == 4

    def test_a_changed_scenario_discards_the_checkpoint(self, tmp_path):
        """Resuming into a different world would blend two experiments."""
        config, paths = self._interrupted(tmp_path)
        checkpoint = read_json(paths.checkpoint_file)
        checkpoint["scenario_digest"] = "something-else"
        write_json(paths.checkpoint_file, checkpoint, indent=None)

        messages = []
        runner = BenchmarkRunner(config, progress=messages.append)
        runner.run_episode(load_scenario("default"), 0)
        runner.close()
        assert any("scenario's parameters changed" in m for m in messages), messages

    def test_a_changed_agent_config_discards_the_checkpoint(self, tmp_path):
        config, paths = self._interrupted(tmp_path)
        checkpoint = read_json(paths.checkpoint_file)
        checkpoint["agent_config_digest"] = "different-agent"
        write_json(paths.checkpoint_file, checkpoint, indent=None)

        messages = []
        runner = BenchmarkRunner(config, progress=messages.append)
        runner.run_episode(load_scenario("default"), 0)
        runner.close()
        assert any("agent configuration changed" in m for m in messages), messages

    def test_a_changed_openttd_version_discards_the_checkpoint(self, tmp_path):
        """A savegame from another build may load and still play differently."""
        config, paths = self._interrupted(tmp_path)
        checkpoint = read_json(paths.checkpoint_file)
        checkpoint["openttd_version"] = "13.0"
        write_json(paths.checkpoint_file, checkpoint, indent=None)

        messages = []
        runner = BenchmarkRunner(config, progress=messages.append)
        runner.run_episode(load_scenario("default"), 0)
        runner.close()
        assert any("OpenTTD version changed" in m for m in messages), messages

    def test_the_feedback_block_survives_the_seam(self, tmp_path):
        """That block belongs to the *next* prompt. Dropping it would send a
        different prompt than an uninterrupted run sends, and a model given a
        different prompt may act differently."""
        _, paths = self._interrupted(tmp_path)
        checkpoint = read_json(paths.checkpoint_file)
        assert checkpoint["feedback"] is not None
        assert checkpoint["feedback"]["action_results"]

    def test_rerun_completed_ignores_checkpoints_entirely(self, tmp_path):
        config, paths = self._interrupted(tmp_path)
        fresh = replace(config, resume=False)
        messages = []
        runner = BenchmarkRunner(fresh, progress=messages.append)
        runner.run_episode(load_scenario("default"), 0)
        runner.close()
        assert not any("resuming" in message for message in messages)


class TestBridgeStability:
    """The GameScript is part of the environment and is re-read every episode.

    Editing it mid-run silently changes the game between episodes. That is not
    hypothetical: it cost a 29-minute three-seed run, where an episode died on a
    library import that the earlier episodes in the same run never had, and the
    surviving episodes were a mix of two different bridges.
    """

    def test_a_run_records_the_bridge_it_played(self, run):
        runner, summary = run
        digest = summary["manifest"]["environment"]["bridge_digest"]
        assert digest and len(digest) == 32

    def test_changing_the_bridge_mid_run_stops_the_run(self, tmp_path, monkeypatch):
        import benchmark.benchmark_runner.runner as runner_module

        config = make_config(tmp_path, turns=2, seeds=(0, 1))
        runner = BenchmarkRunner(config)
        digests = iter(["a" * 32, "b" * 32])
        monkeypatch.setattr(runner_module, "bridge_digest", lambda: next(digests))

        scenario = load_scenario("default")
        runner.run_episode(scenario, 0)
        with pytest.raises(RunnerError, match="changed while this run was in progress"):
            runner.run_episode(scenario, 1)
        runner.close()
