"""The cross-run comparison page.

The leaderboard says which model scored best and the run report says what
happened inside one run. Neither answers the question you have once there is more
than one run in hand: where do they diverge, and when. That is what this page is
for, and what these tests hold it to.

Two of the properties are editorial rather than visual, and they are the ones
worth having a test for: colour must mean exactly one thing, and runs that are
not comparable must say so on the page rather than in a footnote nobody reads.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.dashboard.compare import (
    PANELS,
    EpisodeLine,
    build_comparison,
    load_episodes,
    render_comparison,
)


def _episode(model, seed, *, protocol="3", digest="aaaa", value=1000.0, turns=4):
    return EpisodeLine(
        model=model,
        provider="codex",
        run_id=f"run-{model}",
        scenario_id="default",
        seed=seed,
        turns=turns,
        company_value=value,
        series={
            "turn": [float(index) for index in range(1, turns + 1)],
            "company_value": [float(index) * 100 for index in range(1, turns + 1)],
            "vehicles": [float(index) for index in range(1, turns + 1)],
        },
        protocol_version=protocol,
        agent_digest=digest,
    )


def _specs(html):
    return [json.loads(match) for match in re.findall(r"var spec=(\{.*?\});", html)]


class TestColourMeansModel:
    def test_every_episode_of_a_model_shares_its_colour(self):
        html = render_comparison(
            [_episode("luna", 1), _episode("luna", 2), _episode("terra", 1)]
        )
        colours: dict[str, set[str]] = {}
        for spec in _specs(html):
            for trace in spec["traces"]:
                model = trace["name"].split(" · ")[0]
                colours.setdefault(model, set()).add(trace["line"]["color"])
        assert all(len(seen) == 1 for seen in colours.values()), colours
        assert set(colours) == {"luna", "terra"}
        assert colours["luna"] != colours["terra"]

    def test_every_episode_of_a_model_is_drawn_identically(self):
        """Seeds used to vary the line style, which made a plot of six lines read
        as six different things rather than as two models' worth of spread. The
        hover names an episode and the legend can hide one; the drawing says only
        which model it is."""
        html = render_comparison([_episode("luna", 1), _episode("luna", 2)])
        styles = {json.dumps(trace["line"], sort_keys=True)
                  for trace in _specs(html)[0]["traces"]}
        assert len(styles) == 1, styles

    def test_there_is_one_model_entry_and_one_entry_per_episode(self):
        html = render_comparison(
            [_episode("luna", 1), _episode("luna", 2), _episode("terra", 3)]
        )
        assert html.count('class="legend-item legend-model"') == 2
        assert html.count('class="legend-item legend-seed"') == 3


class TestTheLegendDrivesEveryPlot:
    """Plotly gives each chart its own legend, and clicking it hides a line on
    that chart alone. The question here is what everything looks like without a
    run, and answering it by clicking through nineteen legends is not an answer.

    The clicking itself is exercised against a real DOM (jsdom) rather than here;
    what these hold is the contract that makes it work -- that a trace can be
    found from its legend button by name, with no index bookkeeping in between.
    """

    def test_each_plot_hides_its_own_legend(self):
        html = render_comparison([_episode("luna", 1)])
        for spec in _specs(html):
            assert spec["layout"]["showlegend"] is False

    def test_every_episode_button_names_a_trace_that_exists(self):
        html = render_comparison(
            [_episode("luna", 1), _episode("luna", 2), _episode("terra", 3)]
        )
        buttons = set(re.findall(r'data-trace="([^"]+)"', html))
        drawn = {trace["name"] for spec in _specs(html) for trace in spec["traces"]}
        assert buttons == drawn

    def test_a_model_button_matches_exactly_its_own_episodes(self):
        """Matching is by name prefix, so a model whose name is a prefix of
        another -- 'gpt-5' and 'gpt-5-mini' -- must not drag the other's lines
        with it. The separator is part of the prefix for that reason."""
        html = render_comparison([_episode("gpt-5", 1), _episode("gpt-5-mini", 1)])
        drawn = {trace["name"] for spec in _specs(html) for trace in spec["traces"]}
        matched = [name for name in drawn if name.startswith("gpt-5 · ")]
        assert len(matched) == 1

    def test_the_toggle_script_is_on_the_page(self):
        html = render_comparison([_episode("luna", 1)])
        assert "Plotly.restyle" in html
        assert "legendonly" in html


class TestItSaysWhenRunsAreNotComparable:
    def test_different_protocol_versions_are_called_out(self):
        """The observation changed shape at protocol 3, so an episode from 2 was
        planned against a different game. Drawing both as neighbouring lines
        without saying so invites exactly the wrong reading."""
        html = render_comparison(
            [_episode("luna", 1, protocol="2"), _episode("terra", 1, protocol="3")]
        )
        assert "do not share a protocol" in html

    def test_different_agent_configurations_are_called_out(self):
        html = render_comparison(
            [_episode("luna", 1, digest="aaaa"), _episode("luna", 2, digest="bbbb")]
        )
        assert "do not share an agent" in html

    def test_matching_runs_are_not_warned_about(self):
        html = render_comparison([_episode("luna", 1), _episode("luna", 2)])
        assert "do not share a protocol" not in html
        assert "do not share an agent" not in html


class TestTheShapeOfThePage:
    def test_a_quantity_nothing_recorded_draws_no_empty_panel(self):
        html = render_comparison([_episode("luna", 1)])
        assert html.count('class="panel"') == 2
        assert len(PANELS) > 2

    def test_the_headline_is_the_first_panel(self):
        """OpenTTD's own company value is the headline everywhere else; a reader
        should not have to scroll past nineteen plots to find it."""
        assert PANELS[0][0] == "company_value"

    def test_no_runs_is_a_page_that_says_so_rather_than_a_crash(self):
        assert "No runs found" in render_comparison([])

    def test_the_registry_exists_before_the_first_panel_registers(self):
        """Charts register themselves as the body is parsed. With the library at
        the end of the body every registration throws, and the page still
        contains every box and every config, so nothing looks wrong."""
        html = render_comparison([_episode("luna", 1)])
        assert html.index("window.benchCharts = []") < html.index("window.benchCharts.push")

    def test_the_page_fetches_nothing_when_opened_from_disk(self):
        """`src=` on its own appears inside the minified Plotly bundle as an
        ordinary assignment; what must not appear is a reference to somewhere
        else."""
        html = render_comparison([_episode("luna", 1)])
        assert 'src="http' not in html
        assert "<link" not in html
        assert "@import" not in html


class TestReadingRunsFromDisk:
    def test_a_run_summary_becomes_one_line_per_episode(self, tmp_path):
        summary = {
            "run_id": "r1",
            "manifest": {
                "provider": {"name": "codex", "model": "gpt-5.6-luna"},
                "protocol_version": "3",
                "agent_config": {"digest": "abc123"},
            },
            "episodes": [
                {
                    "scenario_id": "default",
                    "seed": 7,
                    "turns": 2,
                    "company_value": 4200,
                    "series": {"turn": [1, 2], "cash": [100, 200]},
                },
                {"scenario_id": "default", "seed": 8, "series": {}},
            ],
        }
        path = tmp_path / "run_summary.json"
        path.write_text(json.dumps(summary), encoding="utf-8")
        episodes = load_episodes(path)
        # The second has no series, so there is nothing to draw for it.
        assert len(episodes) == 1
        assert episodes[0].model == "gpt-5.6-luna"
        assert episodes[0].seed == 7
        assert episodes[0].company_value == 4200
        assert episodes[0].label == "gpt-5.6-luna · default · seed 7"

    def test_the_protocol_version_is_found_wherever_the_manifest_files_it(self, tmp_path):
        """It is filed under `versions` by the manifest and at the top level by
        older summaries. Reading only one published every run as protocol "?",
        which suppressed the very warning this page exists to raise."""
        for manifest in (
            {"versions": {"protocol_version": "3"}},
            {"protocol_version": "3"},
        ):
            path = tmp_path / "run_summary.json"
            path.write_text(json.dumps({
                "run_id": "r",
                "manifest": manifest,
                "episodes": [{"scenario_id": "d", "seed": 1, "series": {"turn": [1], "cash": [1]}}],
            }), encoding="utf-8")
            assert load_episodes(path)[0].protocol_version == "3"

    def test_building_writes_a_page_for_a_directory_of_runs(self, tmp_path):
        for index, model in enumerate(("luna", "terra")):
            directory = tmp_path / f"run-{model}"
            directory.mkdir()
            (directory / "run_summary.json").write_text(
                json.dumps({
                    "run_id": f"run-{model}",
                    "manifest": {
                        "provider": {"name": "codex", "model": model},
                        "protocol_version": "3",
                        "agent_config": {"digest": "same"},
                    },
                    "episodes": [{
                        "scenario_id": "default",
                        "seed": index,
                        "turns": 2,
                        "company_value": 10,
                        "series": {"turn": [1, 2], "company_value": [1, 10]},
                    }],
                }),
                encoding="utf-8",
            )
        written = build_comparison(tmp_path)
        assert written.exists()
        text = written.read_text(encoding="utf-8")
        assert "luna" in text and "terra" in text


#: The smallest thing a browser will accept as a PNG, so a test can stand in for
#: a captured map without carrying one around.
TINY_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000a49444154789c6360000002000100ffff03000006000557bfabd400"
    "00000049454e44ae426082"
)


class TestWatchingTheBuildout:
    """OpenTTD draws these itself: `screenshot minimap`, one pixel per tile.

    The viewport forms -- `screenshot`, `normal`, `giant`, `world` -- return
    quietly having drawn nothing on a dedicated server, which has no window. The
    minimap renders from the map rather than from the screen, so it is the only
    one that works headless, and it is the one that shows a network appearing.
    """

    @staticmethod
    def _episode_with_frames(root, model, turns, seed=1):
        directory = root / f"{model}-turns"
        directory.mkdir(parents=True, exist_ok=True)
        for turn in range(1, turns + 1):
            frame = directory / f"turn-{turn:04d}"
            frame.mkdir(exist_ok=True)
            (frame / "map.png").write_bytes(TINY_PNG)
        return EpisodeLine(
            model=model, provider="codex", run_id="r", scenario_id="default",
            seed=seed, turns=turns, company_value=1.0,
            series={"turn": list(range(1, turns + 1)),
                    "company_value": [1.0] * turns},
            protocol_version="3", agent_digest="a", turns_dir=directory,
        )

    def test_frames_are_found_in_turn_order(self, tmp_path):
        episode = self._episode_with_frames(tmp_path, "luna", 12)
        frames = episode.frames()
        assert len(frames) == 12
        assert [f.parent.name for f in frames][:3] == ["turn-0001", "turn-0002", "turn-0003"]

    def test_an_empty_frame_is_skipped_rather_than_shown_blank(self, tmp_path):
        """A capture interrupted mid-write leaves a zero-byte file, and a broken
        image in the middle of a replay reads as a map that went black."""
        episode = self._episode_with_frames(tmp_path, "luna", 3)
        (episode.turns_dir / "turn-0002" / "map.png").write_bytes(b"")
        assert len(episode.frames()) == 2

    def test_a_run_that_kept_no_pictures_simply_has_no_replay(self, tmp_path):
        episode = EpisodeLine(
            model="luna", provider="codex", run_id="r", scenario_id="default",
            seed=1, turns=2, company_value=1.0,
            series={"turn": [1, 2], "company_value": [1.0, 2.0]},
            protocol_version="3", agent_digest="a", turns_dir=None,
        )
        assert episode.frames() == []
        assert "Buildout" not in render_comparison([episode])

    def test_one_slider_drives_every_episode(self, tmp_path):
        """The question is what two models had built by the same month. Separate
        players, each at its own turn, would answer a question nobody asked."""
        html = render_comparison([
            self._episode_with_frames(tmp_path, "luna", 4),
            self._episode_with_frames(tmp_path, "terra", 4),
        ])
        assert html.count('id="replay-turn"') == 1
        assert html.count('id="replay-play"') == 1
        # The script also mentions the attribute, so match only the real ones.
        assert len(re.findall(r'data-reel="\d+"', html)) == 2

    def test_the_slider_spans_the_longest_episode(self, tmp_path):
        """A short episode holds its last frame; the slider must still reach the
        end of the long one or the rest of that run is unreachable."""
        html = render_comparison([
            self._episode_with_frames(tmp_path, "luna", 3),
            self._episode_with_frames(tmp_path, "terra", 9),
        ])
        assert 'max="8"' in html

    def test_a_long_episode_is_sampled_rather_than_inlined_whole(self, tmp_path):
        """Frames are embedded so the page opens from disk with no network, so
        the number of them has to be bounded by something."""
        from benchmark.dashboard.compare import MAX_REPLAY_FRAMES

        episode = self._episode_with_frames(tmp_path, "luna", MAX_REPLAY_FRAMES + 40)
        html = render_comparison([episode])
        assert html.count("data:image/png;base64,") == MAX_REPLAY_FRAMES

    def test_the_pictures_are_embedded_not_linked(self, tmp_path):
        html = render_comparison([self._episode_with_frames(tmp_path, "luna", 2)])
        assert "data:image/png;base64," in html
        assert 'src="' not in html.split("Buildout")[1][:4000]


class TestRunsStillBeingPlayed:
    """A run writes manifest.json when it starts and run_summary.json when it
    finishes. Reading only the second means waiting an hour to see the first turn
    of an experiment, which is no way to watch one.
    """

    @staticmethod
    def _started_run(root, model, seed, turns):
        run = root / f"run-{model}-{seed}"
        (run / "episodes" / "default" / f"seed-{seed}" / "turns").mkdir(parents=True)
        (run / "manifest.json").write_text(json.dumps({
            "run_id": run.name,
            "provider": {"provider": "codex", "model": model},
            "versions": {"protocol_version": "3"},
            "agent_config": {"digest": "abc"},
        }), encoding="utf-8")
        for turn in range(1, turns + 1):
            directory = (
                run / "episodes" / "default" / f"seed-{seed}" / "turns" / f"turn-{turn:04d}"
            )
            directory.mkdir()
            (directory / "turn.json").write_text(json.dumps({
                "turn": turn,
                "date": f"1950-{turn:02d}-01",
                "financial": {"company_value": turn * 100, "cash": 1000},
                "logistics": {"vehicles": turn},
                "infrastructure": {"stations": 2},
                "actions": [{"accepted": True}, {"accepted": False}],
            }), encoding="utf-8")
        return run

    def test_a_started_run_is_found_and_read(self, tmp_path):
        from benchmark.dashboard.compare import discover_in_flight, load_in_flight

        self._started_run(tmp_path, "luna", 1, 3)
        found = discover_in_flight(tmp_path)
        assert len(found) == 1
        lines = load_in_flight(found[0])
        assert len(lines) == 1
        assert lines[0].turns == 3
        assert lines[0].in_flight is True
        assert lines[0].series["company_value"] == [100.0, 200.0, 300.0]
        assert lines[0].series["actions_rejected"] == [1.0, 1.0, 1.0]

    def test_a_finished_run_is_not_read_twice(self, tmp_path):
        """It has both files; the summary is the authority, and reading the turn
        directories as well would draw every finished episode twice."""
        from benchmark.dashboard.compare import discover_in_flight

        run = self._started_run(tmp_path, "luna", 1, 2)
        (run / "run_summary.json").write_text("{}", encoding="utf-8")
        assert discover_in_flight(tmp_path) == []

    def test_a_running_line_says_so_where_it_is_read(self, tmp_path):
        from benchmark.dashboard.compare import collect, render_comparison

        self._started_run(tmp_path, "luna", 1, 3)
        episodes = collect([tmp_path])
        assert episodes[0].label.endswith("(running)")
        assert "still being played" in render_comparison(episodes)

    def test_a_turn_caught_mid_write_costs_that_turn_not_the_run(self, tmp_path):
        """The page is built while runs are writing, so a half-written turn is
        expected rather than exceptional."""
        from benchmark.dashboard.compare import load_in_flight

        run = self._started_run(tmp_path, "luna", 1, 3)
        broken = run / "episodes" / "default" / "seed-1" / "turns" / "turn-0003" / "turn.json"
        broken.write_text('{"turn": 3, "date"', encoding="utf-8")
        lines = load_in_flight(run)
        assert lines and lines[0].turns == 2

    def test_finished_and_running_runs_appear_on_one_page(self, tmp_path):
        from benchmark.dashboard.compare import build_comparison

        self._started_run(tmp_path / "live", "luna", 1, 2)
        archive = tmp_path / "done"
        archive.mkdir()
        (archive / "old.json").write_text(json.dumps({
            "run_id": "old",
            "manifest": {
                "provider": {"model": "terra"},
                "versions": {"protocol_version": "3"},
            },
            "episodes": [{
                "scenario_id": "default", "seed": 9, "turns": 2, "company_value": 5,
                "series": {"turn": [1, 2], "company_value": [1, 5]},
            }],
        }), encoding="utf-8")
        written = build_comparison(archive, tmp_path / "live", output=tmp_path / "c.html")
        text = written.read_text(encoding="utf-8")
        assert "luna" in text and "terra" in text
        assert "still being played" in text

    def test_the_running_series_matches_what_the_runner_would_store(self, tmp_path):
        """Both go through the same turn_series, so a line does not change shape
        when its run finishes -- it only gets longer."""
        from benchmark.dashboard.compare import load_in_flight
        from benchmark.metrics.episode import SERIES_FIELDS

        run = self._started_run(tmp_path, "luna", 1, 2)
        series = load_in_flight(run)[0].series
        for name, _, _ in SERIES_FIELDS:
            assert name in series, name
        assert set(series) == {name for name, _, _ in SERIES_FIELDS} | {
            "turn", "actions_proposed", "actions_rejected"
        }
