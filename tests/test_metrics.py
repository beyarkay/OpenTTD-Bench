"""Metrics and aggregation.

Three properties are being defended here:

* a metric is a deterministic pure function of recorded data, so anyone can
  recompute the leaderboard from the traces;
* subjective metrics are quarantined and never become the headline;
* an aggregate never presents a single seed as if it were a score.
"""

from __future__ import annotations

import math

import pytest

from benchmark.metrics import (
    CATEGORIES,
    catalogue,
    compute,
    compute_with_errors,
    metric_names,
    objective_metric_names,
    registry,
)
from benchmark.metrics.aggregate import (
    HEADLINE_METRIC,
    aggregate_metric,
    aggregate_run,
    aggregate_scenario,
    t_critical_95,
)
from benchmark.metrics.episode import EpisodeData, TurnData


def turn(index: int, *, value: int, cash: int = 100_000, **extra) -> TurnData:
    return TurnData(
        turn=index,
        date=f"{1950 + index // 12}-{index % 12 + 1:02d}-01",
        financial={
            "cash": cash,
            "loan": 0,
            "company_value": value,
            "profit": 1_000 * index,
            "revenue": 5_000,
            "costs": 4_000,
            "infrastructure_spend": 10_000,
        },
        logistics={"delivered_units": 100 * index, "waiting_units": 20, "vehicles": 4},
        infrastructure={"stations": 2, "vehicles": 4, "rail_tiles": 0, "road_tiles": 25},
        usage={"input_tokens": 1000, "output_tokens": 200},
        **extra,
    )


def episode(turns: int = 6, **extra) -> EpisodeData:
    return EpisodeData(
        scenario_id="startup_classic",
        scenario_family="startup",
        seed=0,
        turns=tuple(turn(index, value=100_000 + 10_000 * index) for index in range(turns)),
        initial_financial={"cash": 100_000, "company_value": 100_000, "loan": 0},
        wall_time_seconds=12.5,
        **extra,
    )


class TestRegistry:
    def test_the_catalogue_is_large_and_categorised(self):
        assert len(metric_names()) >= 100
        for spec in registry().values():
            assert spec.category in CATEGORIES, spec.name
            assert spec.description.strip(), spec.name

    def test_every_metric_is_named_category_dot_metric(self):
        for name in metric_names():
            assert name.count(".") == 1, name
            assert name.split(".")[0] in CATEGORIES, name

    def test_all_twelve_categories_are_populated(self):
        """The specification lists all of these; an empty one is a gap."""
        populated = {spec.category for spec in registry().values()}
        assert populated == set(CATEGORIES)

    def test_subjective_metrics_are_flagged_and_separated(self):
        subjective = [spec for spec in registry().values() if spec.subjective]
        assert subjective, "the specification asks for human-like metrics"
        for spec in subjective:
            assert spec.category == "subjective", spec.name
            assert spec.name not in objective_metric_names()

    def test_the_catalogue_is_publishable(self):
        entries = catalogue()
        assert len(entries) == len(metric_names())
        for entry in entries:
            assert set(entry) >= {"name", "unit", "description", "subjective"}


class TestComputation:
    def test_every_metric_returns_a_finite_number(self):
        values = compute(episode())
        assert set(values) == set(metric_names())
        for name, value in values.items():
            assert isinstance(value, float), name
            assert math.isfinite(value), name

    def test_metrics_are_deterministic(self):
        assert compute(episode()) == compute(episode())

    def test_an_empty_episode_still_produces_every_metric(self):
        """A failed episode must be a row of neutral values, not a hole."""
        values = compute(episode(turns=0, termination_reason="error", error="boom"))
        assert set(values) == set(metric_names())
        assert all(math.isfinite(value) for value in values.values())

    def test_no_metric_raises_on_sparse_data(self):
        sparse = EpisodeData(
            scenario_id="x", scenario_family="startup", seed=0, turns=(TurnData(0, ""),)
        )
        _, errors = compute_with_errors(sparse)
        assert errors == {}

    def test_growth_metrics_read_the_starting_baseline(self):
        rich = compute(episode())
        assert rich["financial.company_value"] > 0
        # Value rises from 100k to 150k over the fixture, so growth is positive
        # only if the starting figure is read from ``initial_financial``.
        assert rich["growth.value_growth"] > 0

    def test_a_selected_subset_can_be_computed_alone(self):
        values = compute(episode(), names=["financial.company_value"])
        assert list(values) == ["financial.company_value"]


class TestHeadlineMetric:
    """The run is judged on OpenTTD's company value, and on nothing this
    benchmark invented.

    There was a weighted composite over sixteen normalised metrics here. Every
    weight and anchor in it was a judgement this benchmark had no standing to
    make, and calibrating them against OpenTTD's economy would have meant
    inventing a second opinion about a game that already keeps score.
    """

    def test_the_headline_is_company_value(self):
        assert HEADLINE_METRIC == "financial.company_value"

    def test_the_headline_names_a_real_metric(self):
        assert HEADLINE_METRIC in set(metric_names())

    def test_it_is_an_objective_metric(self):
        """A heuristic must never be the number a run is judged on."""
        assert registry()[HEADLINE_METRIC].subjective is False

    def test_a_scenario_aggregate_lifts_it_out(self):
        aggregate = aggregate_scenario(
            "startup_classic",
            "startup",
            {0: {HEADLINE_METRIC: 100.0}, 1: {HEADLINE_METRIC: 300.0}},
        )
        assert aggregate.headline is not None
        assert aggregate.headline.mean == 200.0
        # Still present under its own name, so nothing has to know it is special.
        assert aggregate.metrics[HEADLINE_METRIC].mean == 200.0

    def test_a_better_episode_reports_a_higher_value(self):
        """Same length, same actions, more value: the headline has to notice."""

        def run(step: int) -> float:
            data = EpisodeData(
                scenario_id="startup_classic",
                scenario_family="startup",
                seed=0,
                turns=tuple(
                    turn(index, value=100_000 + step * index, cash=100_000 + step * index)
                    for index in range(24)
                ),
                initial_financial={"cash": 100_000, "company_value": 100_000, "loan": 0},
            )
            return compute(data)[HEADLINE_METRIC]

        assert run(50_000) > run(5_000)


class TestAggregation:
    def test_single_seed_results_carry_a_warning(self):
        """Acceptance criterion 5: a single run must never be presented as a score."""
        single = aggregate_metric("financial.company_value_final", [500_000.0])
        assert single.n == 1
        assert single.single_seed_warning
        assert single.ci95_low == single.ci95_high == single.mean

    def test_two_seeds_still_warn(self):
        assert aggregate_metric("m", [1.0, 2.0]).single_seed_warning

    def test_enough_seeds_stop_warning(self):
        assert not aggregate_metric("m", [1.0, 2.0, 3.0, 4.0, 5.0]).single_seed_warning

    def test_the_interval_uses_the_sample_deviation(self):
        aggregate = aggregate_metric("m", [10.0, 12.0, 14.0, 16.0, 18.0])
        assert aggregate.mean == 14.0
        assert aggregate.median == 14.0
        # sample sd = 3.1623, t(4) = 2.776 -> margin 3.927
        assert abs((aggregate.ci95_high - aggregate.mean) - 3.9267) < 0.01
        assert aggregate.minimum == 10.0 and aggregate.maximum == 18.0

    def test_identical_values_have_no_spread(self):
        aggregate = aggregate_metric("m", [7.0] * 4)
        assert aggregate.stdev == 0.0
        assert aggregate.coefficient_of_variation == 0.0
        assert aggregate.ci95_low == aggregate.ci95_high == 7.0

    def test_zero_mean_does_not_divide_by_zero(self):
        assert aggregate_metric("m", [-1.0, 1.0]).coefficient_of_variation == 0.0

    def test_empty_input_is_a_zero_sample_not_a_crash(self):
        assert aggregate_metric("m", []).n == 0

    def test_t_critical_falls_to_the_normal_limit(self):
        assert t_critical_95(1) > t_critical_95(10) > t_critical_95(1000)
        assert abs(t_critical_95(100_000) - 1.96) < 0.01

    def test_a_run_aggregates_per_scenario_and_overall(self):
        episodes = []
        for seed in range(3):
            data = EpisodeData(
                scenario_id="startup_classic",
                scenario_family="startup",
                seed=seed,
                turns=tuple(
                    turn(index, value=100_000 + 10_000 * (index + seed)) for index in range(6)
                ),
                initial_financial={"cash": 100_000, "company_value": 100_000, "loan": 0},
            )
            episodes.append((data, compute(data)))

        run = aggregate_run(episodes)
        assert run.episode_count == 3
        assert run.overall_headline().n == 3
        assert "startup" in run.by_family()
        assert run.metric_across_run("financial.company_value").n == 3
        # Different seeds gave different worlds, so variance must be reported.
        assert run.metric_across_run("financial.company_value").stdev > 0

    def test_failed_episodes_are_recorded_not_dropped(self):
        data = episode()
        run = aggregate_run(
            [(data, compute(data))], failures={("startup_classic", 7): "provider timeout"}
        )
        assert "provider timeout" in str(run.to_dict())

    def test_aggregating_zero_episodes_is_reported_not_faked(self):
        run = aggregate_run([])
        assert run.episode_count == 0
        assert run.overall_headline().n == 0


class TestSubjectiveMetricsAreQuarantined:
    def test_the_report_can_tell_them_apart(self):
        names = set(metric_names())
        objective = set(objective_metric_names())
        subjective = names - objective
        assert subjective
        assert all(name.startswith("subjective.") for name in subjective)

    def test_their_heuristic_definition_is_documented(self):
        """Subjective by admission: each must explain its own heuristic."""
        for spec in registry().values():
            if spec.subjective:
                assert len(spec.description) > 40, spec.name


class TestEveryMetricHasSomethingToRead:
    """A metric reading a field nothing produces is not a metric, it is a constant.

    Fourteen logistics fields were read and five produced; twenty-six
    infrastructure fields were read and two produced. Every metric downstream of
    a missing one rendered as zero in every report -- and a zero here does not
    read as "not measured", it reads as "the agent built nothing", which is a
    claim about the model. Same failure as a stub returning ``{}``, one layer up.
    """

    @staticmethod
    def _produced(section: str) -> set[str]:
        from benchmark.env.openttd.adapter import OpenTTDEnvironment

        environment = OpenTTDEnvironment.__new__(OpenTTDEnvironment)
        environment._state = {
            "stations": [], "industries": [], "vehicles": [],
            "towns": [], "depots": [], "engines": [], "finance": {},
        }
        environment._structures_built = {"bridges": 0, "tunnels": 0}
        return set(getattr(environment, f"{section}_snapshot")())

    @staticmethod
    def _read(section: str) -> set[str]:
        import re
        from pathlib import Path

        directory = Path(__file__).resolve().parent.parent / "benchmark" / "metrics"
        names: set[str] = set()
        for path in directory.glob("*.py"):
            names |= set(
                re.findall(rf'{section}\.get\("([a-z_]+)"', path.read_text(encoding="utf-8"))
            )
        return names

    @pytest.mark.parametrize("section", ["financial", "logistics", "infrastructure"])
    def test_every_field_a_metric_reads_is_produced(self, section):
        missing = sorted(self._read(section) - self._produced(section))
        assert missing == [], (
            f"metrics read {section} fields the environment never produces: {missing}"
        )


@pytest.mark.parametrize("category", CATEGORIES)
def test_each_category_has_at_least_three_metrics(category):
    count = sum(1 for spec in registry().values() if spec.category == category)
    assert count >= 3, f"{category} has only {count}"
