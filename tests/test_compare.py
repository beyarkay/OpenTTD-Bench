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

    def test_seeds_are_told_apart_without_a_second_colour(self):
        """Colour already means 'model'. Making it mean 'seed' as well would make
        it mean neither, so seeds vary the line style instead."""
        html = render_comparison([_episode("luna", 1), _episode("luna", 2)])
        dashes = {trace["line"]["dash"] for trace in _specs(html)[0]["traces"]}
        assert len(dashes) == 2, dashes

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
