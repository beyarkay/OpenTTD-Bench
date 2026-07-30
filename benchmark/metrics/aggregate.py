"""Aggregation across seeds and scenarios.

The headline number is :data:`HEADLINE_METRIC` -- OpenTTD's own company value at
the end of the episode. There was once a weighted composite over sixteen
normalised metrics instead. It is gone, and its absence is the point: every
weight and anchor in it was a judgement about what matters that the benchmark had
no standing to make, and calibrating them against OpenTTD's economy would have
been inventing a second opinion about a game that already keeps score.

Company value is not a perfect measure of play -- a company can look good on a
lucky map -- but it is *OpenTTD's* measure, it needs no calibration, and nobody
has to be talked into what it means. Everything else is still computed and
published as description rather than score.

The rule that single-run numbers must never be highlighted without aggregate
statistics is enforced structurally: :func:`aggregate_metric` always returns the
full distribution, and :class:`Aggregate.single_seed_warning` is non-empty
whenever fewer than three seeds contributed. The report and leaderboard both
render that warning next to the number.

All statistics are deterministic. The confidence interval is the Student-t interval
on the mean, computed from a small table of critical values -- no bootstrap, no RNG,
no SciPy. For the small sample sizes the benchmark actually uses (3-10 seeds) the
t-interval is both defensible and exactly reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from .episode import EpisodeData, mean, stdev

#: The one number a run is judged on: OpenTTD's company value at the end of the
#: episode. Everything else in the catalogue is published to explain it.
HEADLINE_METRIC = "financial.company_value"

#: Published beside the headline, always. OpenTTD floors company value at
#: :data:`HEADLINE_FLOOR`, so every company that is underwater reports the same
#: headline no matter how far under -- measured in a real run, a company reported
#: GBP 1 at turn 7 and still GBP 1 at turn 8 while its net worth fell another
#: GBP 19,000. Net worth is unclamped and signed, so it says what the headline
#: cannot.
SUPPORTING_METRIC = "financial.net_worth"

#: The value OpenTTD reports for any company whose worth would be zero or less.
HEADLINE_FLOOR = 1.0

#: Two-sided 95% Student-t critical values by degrees of freedom (n-1).
#: Covers the sample sizes the benchmark uses; larger samples fall back to the
#: normal approximation, which is accurate to well under a percent by then.
_T_CRITICAL_95: dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000,
}
_NORMAL_95 = 1.960


def t_critical_95(degrees_of_freedom: int) -> float:
    """Two-sided 95% t critical value, interpolating conservatively."""
    if degrees_of_freedom <= 0:
        return 0.0
    if degrees_of_freedom in _T_CRITICAL_95:
        return _T_CRITICAL_95[degrees_of_freedom]
    # Use the nearest smaller tabulated value, which is the more conservative
    # (wider) interval -- never claim more precision than the table supports.
    candidates = [key for key in _T_CRITICAL_95 if key < degrees_of_freedom]
    if not candidates:
        return _T_CRITICAL_95[1]
    if degrees_of_freedom > 60:
        return _NORMAL_95
    return _T_CRITICAL_95[max(candidates)]


def median(values: list[float]) -> float:
    """Median, averaging the two middle values for even-length samples."""
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


@dataclass(frozen=True)
class Aggregate:
    """The distribution of one metric over a set of episodes."""

    metric: str
    n: int
    mean: float
    median: float
    minimum: float
    maximum: float
    stdev: float
    #: Standard deviation divided by the absolute mean; the seed-variance measure.
    coefficient_of_variation: float
    ci95_low: float
    ci95_high: float
    values: tuple[float, ...] = ()

    @property
    def single_seed_warning(self) -> str:
        """Non-empty when the sample is too small to quote a mean responsibly."""
        if self.n <= 1:
            return (
                "single seed: no variance estimate is possible; this number must not be "
                "presented as a model's score"
            )
        if self.n < 3:
            return f"only {self.n} seeds: the confidence interval is very wide"
        return ""

    def to_dict(self, *, include_values: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "metric": self.metric,
            "n": self.n,
            "mean": self.mean,
            "median": self.median,
            "min": self.minimum,
            "max": self.maximum,
            "stdev": self.stdev,
            "cv": self.coefficient_of_variation,
            "ci95_low": self.ci95_low,
            "ci95_high": self.ci95_high,
            "single_seed_warning": self.single_seed_warning,
        }
        if include_values:
            payload["values"] = list(self.values)
        return payload


def aggregate_metric(name: str, values: Iterable[float]) -> Aggregate:
    """Aggregate one metric's values across seeds."""
    samples = [float(value) for value in values]
    count = len(samples)
    if count == 0:
        return Aggregate(name, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ())

    average = mean(samples)
    deviation = stdev(samples)
    # Sample standard deviation (n-1) for the interval; stdev() is the population
    # form, which understates the spread for small samples.
    if count > 1:
        sample_sd = math.sqrt(
            sum((value - average) ** 2 for value in samples) / (count - 1)
        )
        margin = t_critical_95(count - 1) * sample_sd / math.sqrt(count)
    else:
        margin = 0.0

    return Aggregate(
        metric=name,
        n=count,
        mean=round(average, 6),
        median=round(median(samples), 6),
        minimum=round(min(samples), 6),
        maximum=round(max(samples), 6),
        stdev=round(deviation, 6),
        coefficient_of_variation=round(deviation / abs(average), 6) if average else 0.0,
        ci95_low=round(average - margin, 6),
        ci95_high=round(average + margin, 6),
        values=tuple(round(value, 6) for value in samples),
    )


@dataclass
class ScenarioAggregate:
    """Aggregated results for one scenario across its seeds."""

    scenario_id: str
    family: str
    seeds: tuple[int, ...]
    metrics: dict[str, Aggregate] = field(default_factory=dict)
    #: Company value across the seeds. The same object also appears in
    #: ``metrics`` under its full name; it is lifted out because it is the number
    #: the report leads with.
    headline: Aggregate | None = None
    #: Net worth across the seeds; see :data:`SUPPORTING_METRIC`.
    supporting: Aggregate | None = None
    #: Episodes that ended in an error rather than a game outcome.
    failed_episodes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "family": self.family,
            "seeds": list(self.seeds),
            "n": len(self.seeds),
            "metrics": {name: value.to_dict() for name, value in sorted(self.metrics.items())},
            "headline_metric": HEADLINE_METRIC,
            "headline": self.headline.to_dict() if self.headline else None,
            "supporting_metric": SUPPORTING_METRIC,
            "supporting": self.supporting.to_dict() if self.supporting else None,
            "failed_episodes": list(self.failed_episodes),
        }


def aggregate_scenario(
    scenario_id: str,
    family: str,
    per_seed_metrics: dict[int, dict[str, float]],
    *,
    failed: dict[int, str] | None = None,
) -> ScenarioAggregate:
    """Aggregate every metric across the seeds of one scenario."""
    seeds = tuple(sorted(per_seed_metrics))
    names: set[str] = set()
    for values in per_seed_metrics.values():
        names |= set(values)

    aggregates: dict[str, Aggregate] = {}
    for name in sorted(names):
        aggregates[name] = aggregate_metric(
            name, [per_seed_metrics[seed].get(name, 0.0) for seed in seeds]
        )

    return ScenarioAggregate(
        scenario_id=scenario_id,
        family=family,
        seeds=seeds,
        metrics=aggregates,
        headline=aggregates.get(HEADLINE_METRIC),
        supporting=aggregates.get(SUPPORTING_METRIC),
        failed_episodes=tuple(
            f"seed {seed}: {reason}" for seed, reason in sorted((failed or {}).items())
        ),
    )


@dataclass
class RunAggregate:
    """Aggregated results for a whole run."""

    scenarios: dict[str, ScenarioAggregate] = field(default_factory=dict)

    @property
    def episode_count(self) -> int:
        return sum(len(scenario.seeds) for scenario in self.scenarios.values())

    def overall_headline(self) -> Aggregate:
        """Company value aggregated over every episode in the run.

        Uses per-episode values rather than averaging per-scenario means, so a
        scenario run with more seeds is not silently down-weighted.
        """
        values: list[float] = []
        for scenario in self.scenarios.values():
            if scenario.headline:
                values.extend(scenario.headline.values)
        return aggregate_metric(HEADLINE_METRIC, values)

    def overall_supporting(self) -> Aggregate:
        """Net worth over every episode; see :data:`SUPPORTING_METRIC`."""
        values: list[float] = []
        for scenario in self.scenarios.values():
            if scenario.supporting:
                values.extend(scenario.supporting.values)
        return aggregate_metric(SUPPORTING_METRIC, values)

    def by_family(self) -> dict[str, Aggregate]:
        """Company value aggregated per scenario family."""
        grouped: dict[str, list[float]] = {}
        for scenario in self.scenarios.values():
            if scenario.headline:
                grouped.setdefault(scenario.family, []).extend(scenario.headline.values)
        return {
            family: aggregate_metric(f"{HEADLINE_METRIC}:{family}", values)
            for family, values in sorted(grouped.items())
        }

    def metric_across_run(self, name: str) -> Aggregate:
        """One metric aggregated over every episode."""
        values: list[float] = []
        for scenario in self.scenarios.values():
            aggregate = scenario.metrics.get(name)
            if aggregate:
                values.extend(aggregate.values)
        return aggregate_metric(name, values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_count": self.episode_count,
            "scenario_count": len(self.scenarios),
            "headline_metric": HEADLINE_METRIC,
            "overall_headline": self.overall_headline().to_dict(),
            "supporting_metric": SUPPORTING_METRIC,
            "overall_supporting": self.overall_supporting().to_dict(),
            "by_family": {name: value.to_dict() for name, value in self.by_family().items()},
            "scenarios": {
                name: scenario.to_dict() for name, scenario in sorted(self.scenarios.items())
            },
        }


def aggregate_run(
    episode_metrics: list[tuple[EpisodeData, dict[str, float]]],
    *,
    failures: dict[tuple[str, int], str] | None = None,
) -> RunAggregate:
    """Aggregate a whole run from per-episode metric dictionaries."""
    grouped: dict[str, dict[int, dict[str, float]]] = {}
    families: dict[str, str] = {}
    for episode, values in episode_metrics:
        grouped.setdefault(episode.scenario_id, {})[episode.seed] = values
        families[episode.scenario_id] = episode.scenario_family

    failure_map: dict[str, dict[int, str]] = {}
    for (scenario_id, seed), reason in (failures or {}).items():
        failure_map.setdefault(scenario_id, {})[seed] = reason

    run = RunAggregate()
    for scenario_id, per_seed in sorted(grouped.items()):
        run.scenarios[scenario_id] = aggregate_scenario(
            scenario_id,
            families.get(scenario_id, ""),
            per_seed,
            failed=failure_map.get(scenario_id),
        )
    return run
