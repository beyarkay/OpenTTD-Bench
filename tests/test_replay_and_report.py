"""Replay reconstruction, the static viewer, and the report/leaderboard.

Reconstruction is how the determinism claim is *checked* rather than asserted: the
recorded actions are re-executed against a fresh environment at the same seed and
every turn's state digest must match. The reporting tests exist mostly to defend
one editorial rule from the brief -- a single-seed number is never presented as a
score, and subjective metrics never sit next to objective ones without saying so.
"""

from __future__ import annotations

import json

import pytest

from benchmark.benchmark_runner.config import AgentConfig, ProviderConfig, RunConfig
from benchmark.benchmark_runner.runner import BenchmarkRunner
from benchmark.core.jsonio import read_json, read_jsonl, write_json
from benchmark.dashboard.build import (
    build,
    build_leaderboard,
    discover_summaries,
    load_submission,
    render_dashboard,
)
from benchmark.dashboard.report import render_run_report
from benchmark.providers.base import InferenceParams
from benchmark.replay.reader import ReplayError, find_episodes, load_replay
from benchmark.replay.reconstruct import reconstruct, reconstruct_run
from benchmark.replay.viewer import render_replay_viewer
from benchmark.scenarios import load_scenario

SCRIPT = [
    json.dumps(
        {
            "thoughts": "borrow, then hold",
            "plan": {"horizon_turns": 8, "goals": ["stay solvent"]},
            "actions": [
                {"action": "TakeLoan", "amount": 50_000},
                {"action": "SellVehicle", "vehicle_id": 4242},
            ],
        }
    ),
    json.dumps({"thoughts": "hold", "actions": [{"action": "SkipTurn"}]}),
]


def build_run(tmp_path, *, scenarios=("startup_classic",), seeds=(0,), turns=5, name="rep"):
    config = RunConfig(
        run_name=name,
        provider=ProviderConfig(
            name="mock", model="mock-1", options={"responses": SCRIPT, "repeat_last": True}
        ),
        inference=InferenceParams(thinking="none"),
        agent=AgentConfig(parse_retries=0),
        scenarios=tuple(scenarios),
        seeds=tuple(seeds),
        max_turns=turns,
        output_dir=str(tmp_path),
    )
    runner = BenchmarkRunner(config)
    summary = runner.run()
    runner.close()
    return runner.artifacts.root, summary


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    return build_run(tmp_path_factory.mktemp("run"), seeds=(0, 1), turns=5)


class TestReplayReading:
    def test_an_episode_loads_with_every_turn(self, finished_run):
        root, _ = finished_run
        episodes = find_episodes(root)
        assert len(episodes) == 2
        replay = load_replay(episodes[0])
        assert len(replay) == 5
        assert replay.scenario_id == "startup_classic"

    def test_a_turn_exposes_everything_that_was_recorded(self, finished_run):
        root, _ = finished_run
        replay = load_replay(find_episodes(root)[0])
        first = replay.turns[0]
        assert first.state["turn"] == 0
        assert first.prompt
        assert first.response == SCRIPT[0]
        assert first.date
        assert [action["action"] for action in first.accepted] == ["TakeLoan"]
        assert [record["action"]["action"] for record in first.rejected] == ["SellVehicle"]
        assert first.rejected[0]["errors"]
        assert first.thoughts == "borrow, then hold"
        assert first.plan_goals == ["stay solvent"]

    def test_the_recorded_digests_are_available_for_verification(self, finished_run):
        root, _ = finished_run
        replay = load_replay(find_episodes(root)[0])
        digests = replay.recorded_digests
        assert len(digests) == 5
        assert all(digests)
        # One accepted action per turn: the rejected ones are recorded too, but
        # only accepted actions are re-executed during reconstruction.
        assert replay.action_count == 5

    def test_a_directory_that_is_not_an_episode_is_refused(self, tmp_path):
        with pytest.raises(ReplayError):
            load_replay(tmp_path / "nope")


class TestReconstruction:
    def test_a_recorded_episode_reproduces_bit_for_bit(self, finished_run):
        """Acceptance criterion 1 and 6, checked rather than claimed."""
        root, _ = finished_run
        result = reconstruct(find_episodes(root)[0])
        assert result.ok, result.summary()
        assert result.divergences == []
        assert result.turns_replayed == 5
        assert result.actions_replayed == 5  # accepted actions only
        assert not result.unverified

    def test_every_episode_in_a_run_reproduces(self, finished_run):
        root, _ = finished_run
        results = reconstruct_run(root)
        assert len(results) == 2
        assert all(result.ok for result in results)

    def test_a_tampered_digest_is_caught(self, tmp_path):
        """The check has to be able to fail, or it proves nothing."""
        root, _ = build_run(tmp_path, turns=4, name="tamper")
        episode = find_episodes(root)[0]
        records = read_jsonl(episode / "replay.jsonl")
        records[2]["state_digest"] = "0" * 32
        (episode / "replay.jsonl").unlink()
        for record in records:
            with (episode / "replay.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

        result = reconstruct(episode)
        assert not result.ok
        assert result.divergences[0].kind == "state_digest"
        assert result.divergences[0].turn == 3

    def test_a_changed_scenario_refuses_to_verify(self, tmp_path):
        """Replaying against a different world would produce a meaningless pass."""
        root, _ = build_run(tmp_path, turns=3, name="drift")
        episode = find_episodes(root)[0]
        with pytest.raises(ReplayError, match="startup_lean"):
            reconstruct(episode, scenario=load_scenario("startup_lean"))

    def test_strict_mode_also_requires_the_same_actions_to_be_permitted(
        self, finished_run
    ):
        root, _ = finished_run
        strict = reconstruct(find_episodes(root)[0], strict=True)
        lenient = reconstruct(find_episodes(root)[0], strict=False)
        assert strict.ok and lenient.ok
        assert strict.digests == lenient.digests


class TestReplayViewer:
    def test_the_viewer_renders_a_self_contained_page(self, finished_run):
        root, _ = finished_run
        html = render_replay_viewer(load_replay(find_episodes(root)[0]))
        assert "<!doctype html>" in html.lower()
        # No third-party runtime dependencies means no external assets either.
        assert "http://" not in html.replace("http://www.w3.org", "")
        assert "startup_classic" in html

    def test_the_viewer_shows_the_decision_history(self, finished_run):
        root, _ = finished_run
        html = render_replay_viewer(load_replay(find_episodes(root)[0]))
        assert "borrow, then hold" in html
        assert "TakeLoan" in html
        # Rejections are part of the history, not something to hide.
        assert "SellVehicle" in html

    def test_the_viewer_escapes_recorded_text(self, tmp_path):
        """Model output is untrusted input to the report generator."""
        config = RunConfig(
            run_name="escape",
            provider=ProviderConfig(
                name="mock",
                model="mock-1",
                options={
                    "responses": [
                        json.dumps(
                            {
                                "thoughts": "<script>alert('x')</script>",
                                "actions": [{"action": "SkipTurn"}],
                            }
                        )
                    ]
                },
            ),
            inference=InferenceParams(thinking="none"),
            scenarios=("startup_classic",),
            seeds=(0,),
            max_turns=1,
            output_dir=str(tmp_path),
        )
        runner = BenchmarkRunner(config)
        runner.run()
        root = runner.artifacts.root
        runner.close()

        html = render_replay_viewer(load_replay(find_episodes(root)[0]))
        assert "<script>alert" not in html
        assert "&lt;script&gt;" in html


class TestRunReport:
    def test_the_report_is_static_self_contained_html(self, finished_run):
        root, summary = finished_run
        html = render_run_report(summary)
        assert "<!doctype html>" in html.lower()
        assert "<script src" not in html
        assert "@import" not in html
        assert (root / "report.html").exists()

    def test_the_report_states_what_would_be_needed_to_reproduce_it(self, finished_run):
        _, summary = finished_run
        html = render_run_report(summary)
        for expected in ("startup_classic", "CompositeScore-v1", "mock-1"):
            assert expected in html

    def test_no_aggregate_is_shown_without_its_sample_size(self, finished_run):
        _, summary = finished_run
        html = render_run_report(summary)
        assert "n=2" in html or "n = 2" in html
        assert "95%" in html

    def test_a_single_seed_report_carries_the_warning_prominently(self, tmp_path):
        _, summary = build_run(tmp_path, seeds=(0,), turns=3, name="single")
        html = render_run_report(summary)
        assert "single seed" in html.lower()

    def test_subjective_metrics_are_shown_separately_and_labelled(self, finished_run):
        _, summary = finished_run
        html = render_run_report(summary)
        lowered = html.lower()
        assert "subjective" in lowered
        assert "heuristic" in lowered

    def test_the_machine_readable_summary_carries_the_whole_run(self, finished_run):
        root, _ = finished_run
        summary = read_json(root / "run_summary.json")
        assert summary["episode_count"] == 2
        assert summary["aggregate"]["scenarios"]["startup_classic"]["metrics"]
        assert summary["manifest"]["versions"]["benchmark_version"]
        # Raw per-episode values are published, not just the summary statistics,
        # so a reader can derive their own analysis.
        metric = summary["aggregate"]["scenarios"]["startup_classic"]["metrics"][
            "financial.company_value"
        ]
        assert len(metric["values"]) == 2


class TestLeaderboard:
    def test_runs_are_discovered_and_loaded(self, finished_run):
        root, _ = finished_run
        summaries = discover_summaries(root.parent)
        assert summaries
        submission = load_submission(summaries[0])
        assert submission.model == "mock-1"
        assert submission.episode_count == 2
        assert submission.seeds == (0, 1)
        assert submission.agent_digest != "?"

    def test_the_leaderboard_ranks_and_keeps_the_constituents(self, tmp_path):
        first, _ = build_run(tmp_path, seeds=(0, 1), turns=4, name="alpha")
        second, _ = build_run(tmp_path, seeds=(0, 1), turns=6, name="beta")
        submissions = [load_submission(path) for path in discover_summaries(tmp_path)]
        assert len(submissions) == 2

        leaderboard = build_leaderboard(submissions)
        assert leaderboard["composite_version"] == "CompositeScore-v1"
        assert len(leaderboard["entries"]) == 2
        for entry in leaderboard["entries"]:
            assert entry["composite"]["n"] == 2
            # The composite is never published alone: its per-group breakdown and
            # the headline objective metrics travel with it.
            assert entry["composite_group_scores"]
            assert entry["headline_metrics"]["financial.company_value"]
            assert entry["agent_config_digest"]
            assert entry["agent"]["memory_mode"]

    def test_local_models_report_no_price_rather_than_a_fake_one(self, finished_run):
        root, _ = finished_run
        submission = load_submission(root / "run_summary.json")
        assert submission.cost_usd == 0.0
        assert submission.cost_efficiency == 0.0
        # The token axis is what makes an unpriced model comparable at all.
        assert submission.total_tokens > 0
        assert submission.token_efficiency > 0

    def test_the_dashboard_notes_when_entries_are_not_comparable(self, tmp_path):
        stateful, _ = build_run(tmp_path, seeds=(0,), turns=3, name="one")
        submissions = [load_submission(path) for path in discover_summaries(tmp_path)]
        html = render_dashboard(submissions)
        assert "<!doctype html>" in html.lower()
        # A single-seed entry on a leaderboard must say so.
        assert "single seed" in html.lower()
        # And the agent scaffolding is displayed alongside the score.
        assert "agent" in html.lower()

    def test_building_writes_both_the_page_and_the_json(self, tmp_path):
        build_run(tmp_path, seeds=(0,), turns=3, name="publish")
        output = tmp_path / "site"
        leaderboard = build(tmp_path, output_dir=output)
        assert (output / "index.html").exists()
        assert (output / "leaderboard.json").exists()
        assert leaderboard["entries"]

    def test_an_empty_results_directory_produces_an_empty_leaderboard(self, tmp_path):
        assert build(tmp_path, output_dir=tmp_path / "out")["entries"] == []
