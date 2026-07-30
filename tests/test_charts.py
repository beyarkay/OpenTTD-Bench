"""The report's charts.

Two properties matter and neither is about how the chart looks. A report must
open from disk with no network, because that is how anyone actually reads one;
and re-rendering the same run must produce the same bytes, because these
artefacts get compared.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.dashboard.charts import (
    bar_chart,
    chart_library_tag,
    line_chart,
    reset_chart_ids,
    sparkline,
)
from benchmark.dashboard.report import render_run_report

SUMMARY = {
    "run_id": "test-run",
    "episode_count": 2,
    "failed_episode_count": 0,
    "cost_usd": 0.0,
    "usage": {"total_tokens": 100, "reasoning_tokens": 0},
    "wall_time_seconds": 12.0,
    "manifest": {"versions": {"benchmark_version": "0.1.0"}, "provider": {"model": "m"}},
    "aggregate": {"overall_headline": {"mean": 5000.0, "n": 2}, "scenarios": {}, "metrics": {}},
    "episodes": [
        {
            "scenario_id": "startup_classic",
            "seed": seed,
            "company_value": 1000,
            "turns": 3,
            "metrics": {},
            "series": {
                "turn": [1.0, 2.0, 3.0],
                "cash": [100.0, 200.0, 150.0],
                "company_value": [10.0, 20.0, 30.0],
                "loan": [0.0, 0.0, 0.0],
                "vehicles": [0.0, 1.0, 2.0],
                "idle_vehicles": [0.0, 0.0, 0.0],
                "stations": [0.0, 2.0, 2.0],
                "units_delivered": [0.0, 0.0, 5.0],
                "revenue": [0.0, 0.0, 50.0],
                "costs": [10.0, 10.0, 10.0],
                "profit": [-10.0, -10.0, 40.0],
                "actions_proposed": [3.0, 2.0, 1.0],
                "actions_rejected": [1.0, 0.0, 0.0],
            },
        }
        for seed in (0, 1)
    ],
}


class TestSelfContained:
    def test_the_library_is_inlined_not_linked(self):
        """A CDN link would make the report unreadable offline, and would silently
        change what it renders as the CDN's version moves."""
        tag = chart_library_tag()
        assert "Chart.js v4.4.1" in tag
        assert "src=" not in tag

    def test_a_rendered_report_fetches_nothing(self):
        html = render_run_report(SUMMARY)
        assert 'src="http' not in html
        assert "<link" not in html
        assert "@import" not in html


class TestDeterminism:
    def test_the_same_run_renders_the_same_bytes(self):
        assert render_run_report(SUMMARY) == render_run_report(SUMMARY)

    def test_canvas_ids_restart_for_each_report(self):
        reset_chart_ids()
        first = line_chart([("a", [1.0, 2.0])])
        reset_chart_ids()
        assert line_chart([("a", [1.0, 2.0])]) == first


class TestLineChart:
    def test_series_become_chart_datasets(self):
        html = line_chart([("cash", [1.0, 2.0, 3.0]), ("loan", [0.0, 0.0, 1.0])], title="Money")
        config = _config(html)
        labels = [dataset["label"] for dataset in config["data"]["datasets"]]
        assert labels == ["cash", "loan"]
        assert config["data"]["datasets"][0]["data"] == [1.0, 2.0, 3.0]

    def test_hovering_reports_every_series_at_that_turn(self):
        """The question at turn 30 is what everything was doing, not one line."""
        html = line_chart([("a", [1.0, 2.0])])
        config = _config(html)
        assert config["options"]["interaction"]["mode"] == "index"
        assert config["options"]["interaction"]["intersect"] is False

    def test_the_legend_is_present_so_series_can_be_isolated(self):
        html = line_chart([("a", [1.0]), ("b", [2.0])])
        config = _config(html)
        assert config["options"]["plugins"]["legend"]["position"] == "bottom"

    def test_x_labels_default_to_turn_numbers_starting_at_one(self):
        html = line_chart([("a", [1.0, 2.0, 3.0])])
        config = _config(html)
        assert config["data"]["labels"] == [1, 2, 3]

    def test_empty_series_say_so_rather_than_drawing_an_empty_axis(self):
        assert "no data" in line_chart([], title="Money")
        assert "no data" in line_chart([("a", [])], title="Money")


class TestBarChart:
    def test_items_become_one_labelled_bar_each(self):
        html = bar_chart([("startup/s0", 0.4), ("startup/s1", 0.6)], title="Composite")
        config = _config(html)
        assert config["data"]["labels"] == ["startup/s0", "startup/s1"]
        assert config["data"]["datasets"][0]["data"] == [0.4, 0.6]
        assert config["options"]["indexAxis"] == "y"

    def test_it_grows_with_the_number_of_bars(self):
        """A fixed height turns twenty episodes into an unreadable smear."""
        small = bar_chart([("a", 1.0)])
        large = bar_chart([(f"s{index}", 1.0) for index in range(20)])
        assert _height(large) > _height(small)


class TestSparkline:
    def test_it_stays_plain_svg(self):
        """It lives in a table cell with no axes or interaction; a canvas per row
        would cost far more than it returns."""
        assert sparkline([1.0, 2.0, 3.0]).startswith("<svg")

    def test_a_single_point_draws_nothing(self):
        assert sparkline([1.0]) == ""


def _config(html: str) -> dict:
    """The Chart.js config out of a rendered chart.

    Sliced rather than regex-matched: the JSON contains braces, so any pattern
    ending at the last brace also swallows the closure that follows it.
    """
    start = html.index("new Chart(")
    start = html.index("{", html.index(",", start))
    end = html.index(");});", start)
    return json.loads(html[start:end])


def _height(html: str) -> int:
    return int(re.search(r"height:(\d+)px", html).group(1))


class TestScriptOrdering:
    """The registry must exist before any chart registers itself.

    Charts emit an inline script as the body is parsed. When the library sat at
    the end of the body, every one of those ran against an undefined
    `window.benchCharts`, threw, and no chart was drawn -- while the HTML still
    contained every canvas and every config, so nothing about the output looked
    wrong.
    """

    def test_the_registry_is_defined_before_the_first_chart_registers(self):
        html = render_run_report(SUMMARY)
        defines = html.index("window.benchCharts = []")
        first_push = html.index("window.benchCharts.push")
        assert defines < first_push, "charts register before the registry exists"

    def test_the_library_is_defined_before_the_first_canvas(self):
        html = render_run_report(SUMMARY)
        assert html.index("Chart.js v4.4.1") < html.index("<canvas")
