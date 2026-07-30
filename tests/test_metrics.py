"""Metrics, aggregation, and the composite score.

Three properties are being defended here:

* a metric is a deterministic pure function of recorded data, so anyone can
  recompute the leaderboard from the traces;
* subjective metrics are quarantined out of the composite;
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
from benchmark.metrics.aggregate import aggregate_metric, aggregate_run, t_critical_95
from benchmark.metrics.composite import (
    COMPONENTS,
    COMPONENT_GROUPS,
    compute_composite,
    definition,
)
from benchmark.metrics.episode import EpisodeData, TurnData
from benchmark.version import COMPOSITE_SCORE_VERSION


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


class TestComposite:
    def test_weights_sum_to_one(self):
        assert abs(sum(component.weight for component in COMPONENTS) - 1.0) < 1e-9

    def test_group_weights_match_the_documented_split(self):
        by_group = {
            name: round(sum(component.weight for component in components), 6)
            for name, components in COMPONENT_GROUPS.items()
        }
        assert by_group == {
            "financial": 0.30,
            "logistics": 0.20,
            "efficiency": 0.15,
            "growth": 0.15,
            "robustness": 0.10,
            "decision_quality": 0.10,
        }

    def test_the_score_is_bounded(self):
        for values in ({}, compute(episode()), {name: 1e12 for name in metric_names()}):
            result = compute_composite(values)
            assert 0.0 <= result.score <= 1.0

    def test_the_working_is_always_shown(self):
        """The leaderboard must be able to display the constituents, not just the
        roll-up, so every component reports its raw and normalised value."""
        result = compute_composite(compute(episode()))
        assert len(result.breakdown) == len(COMPONENTS)
        for entry in result.breakdown:
            assert set(entry) >= {"metric", "raw", "normalised", "weight", "contribution"}
        total = sum(entry["contribution"] for entry in result.breakdown)
        assert abs(total - result.score) < 1e-6

    def test_missing_metrics_contribute_zero_and_are_marked(self):
        result = compute_composite({})
        assert result.score == 0.0
        assert all(entry["present"] is False for entry in result.breakdown)

    def test_no_subjective_metric_enters_the_composite(self):
        subjective = {spec.name for spec in registry().values() if spec.subjective}
        assert {component.metric for component in COMPONENTS} & subjective == set()

    def test_every_component_names_a_real_metric(self):
        known = set(metric_names())
        for component in COMPONENTS:
            assert component.metric in known, component.metric

    def test_the_score_is_versioned_and_self_describing(self):
        payload = definition()
        assert payload["version"] == COMPOSITE_SCORE_VERSION == "CompositeScore-v1"
        # Fixed anchors rather than cohort percentiles: adding a model to the
        # leaderboard must not change anyone else's score.
        assert "percentile" in payload["normalisation"].lower()
        assert "not" in payload["normalisation"].lower()
        assert payload["note"]
        published = {
            component["metric"]
            for group in payload["groups"].values()
            for component in group["components"]
        }
        assert published == {component.metric for component in COMPONENTS}
        for group in payload["groups"].values():
            for component in group["components"]:
                # Every constituent publishes its own transform and anchor, so a
                # reader can recompute the score by hand.
                assert set(component) >= {"metric", "weight", "transform", "anchor"}

    def test_a_better_episode_scores_higher(self):
        """Same length, same actions, more value: the score has to notice."""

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
            return compute_composite(compute(data)).score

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
        assert run.overall_composite().n == 3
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
        assert run.overall_composite().n == 0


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


@pytest.mark.parametrize("category", CATEGORIES)
def test_each_category_has_at_least_three_metrics(category):
    count = sum(1 for spec in registry().values() if spec.category == category)
    assert count >= 3, f"{category} has only {count}"
