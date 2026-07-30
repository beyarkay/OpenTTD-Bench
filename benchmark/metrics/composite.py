"""The composite score: explicitly versioned, transparent, and optional.

The brief is emphatic that no single scalar should be optimised around. This module
therefore exists under tight constraints:

* the composite is **versioned** (``CompositeScore-v1``) and its full definition is
  published with every run;
* it is a **transparent weighted sum** of normalised objective metrics -- no learned
  weights, no hidden terms;
* **subjective metrics are excluded** entirely;
* every leaderboard that shows the composite must also show its constituents, which
  :mod:`benchmark.dashboard` enforces;
* normalisation uses **fixed, documented anchors** rather than the cohort's own
  distribution. Percentile-against-cohort scoring would mean a model's score changed
  when unrelated models were added to the leaderboard, which is incompatible with
  "reproducible given a pinned benchmark version".

Changing any weight or anchor requires a new version string. Old results keep their
recorded version, so a leaderboard can always say which formula produced a number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..version import COMPOSITE_SCORE_VERSION


@dataclass(frozen=True)
class Component:
    """One normalised input to the composite."""

    metric: str
    weight: float
    #: How the raw value is mapped into ``0..1``.
    transform: str
    #: Transform parameter: the anchor value for ``log``/``linear``, unused for others.
    anchor: float = 1.0
    description: str = ""

    def normalise(self, value: float) -> float:
        """Map a raw metric value into ``0..1``."""
        return _apply(self.transform, value, self.anchor)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "weight": self.weight,
            "transform": self.transform,
            "anchor": self.anchor,
            "description": self.description,
        }


def _apply(transform: str, value: float, anchor: float) -> float:
    """Normalisation transforms, all clamped to ``0..1``.

    ``log`` is used for money and volume metrics, which span orders of magnitude:
    a linear scale would make the difference between a good and an excellent run
    invisible next to the difference between a failed and a mediocre one.
    """
    if transform == "unit":
        # Already a 0..1 ratio.
        return _clamp(value)
    if transform == "linear":
        return _clamp(value / anchor) if anchor else 0.0
    if transform == "log":
        # log1p scaling against an anchor that maps to 1.0.
        if value <= 0 or anchor <= 0:
            return 0.0
        return _clamp(math.log1p(value) / math.log1p(anchor))
    if transform == "inverse_unit":
        # A 0..1 metric where lower is better.
        return _clamp(1.0 - value)
    if transform == "inverse_linear":
        # Lower is better, anchored: 0 scores 1.0, anchor scores 0.0.
        if anchor <= 0:
            return 0.0
        return _clamp(1.0 - value / anchor)
    if transform == "ratio_around_one":
        # For recovery ratios: 1.0 (unaffected) scores 0.5, 2.0 or better scores 1.0.
        return _clamp(value / 2.0)
    raise ValueError(f"unknown composite transform {transform!r}")


def _clamp(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


#: Named groups, so the report can show where a score came from.
COMPONENT_GROUPS: dict[str, tuple[Component, ...]] = {
    "financial": (
        Component(
            "growth.value_growth",
            0.16,
            "log",
            2_000_000,
            "Company value gained. £2M gain scores 1.0 on a log scale.",
        ),
        Component(
            "financial.operating_margin",
            0.08,
            "unit",
            description="Cumulative profit as a share of revenue.",
        ),
        Component(
            "financial.roi",
            0.06,
            "linear",
            1.0,
            "Return on invested capital; 100% return scores 1.0.",
        ),
    ),
    "logistics": (
        Component(
            "logistics.cargo_delivered",
            0.08,
            "log",
            60_000,
            "Units delivered. 60,000 units scores 1.0 on a log scale.",
        ),
        Component(
            "logistics.route_validity",
            0.06,
            "unit",
            description="Share of the fleet with a traversable route.",
        ),
        Component(
            "logistics.station_utilisation",
            0.06,
            "unit",
            description="Mean final station rating.",
        ),
    ),
    "efficiency": (
        Component(
            "efficiency.construction_efficiency",
            0.09,
            "linear",
            4.0,
            "Revenue per pound of construction spend; 4x scores 1.0.",
        ),
        Component(
            "efficiency.vehicle_lifetime_utilisation",
            0.06,
            "unit",
            description="Mean share of the fleet in motion, across the episode.",
        ),
    ),
    "growth": (
        Component(
            "growth.compound_annual_growth",
            0.09,
            "linear",
            0.60,
            "CAGR of company value; 60% per year scores 1.0.",
        ),
        Component(
            "growth.time_to_first_delivery",
            0.06,
            "inverse_linear",
            24.0,
            "Turns to the first delivery; 24 turns or more scores 0.0.",
        ),
    ),
    "robustness": (
        Component(
            "robustness.survived",
            0.05,
            "unit",
            description="Reached the turn limit without bankruptcy.",
        ),
        Component(
            "robustness.recovery_after_industry_closure",
            0.03,
            "ratio_around_one",
            description="Profit after the first industry closure relative to before.",
        ),
        Component(
            "robustness.cash_crisis_turns",
            0.02,
            "inverse_linear",
            20.0,
            "Turns spent near insolvency; 20 or more scores 0.0.",
        ),
    ),
    "decision_quality": (
        Component(
            "decision_quality.repeated_rejection_rate",
            0.04,
            "inverse_unit",
            description="Share of rejections that repeated an earlier identical rejection.",
        ),
        Component(
            "decision_quality.thrashing",
            0.03,
            "inverse_unit",
            description="Share of turns whose work was undone shortly after.",
        ),
        Component(
            "decision_quality.parse_failure_rate",
            0.03,
            "inverse_unit",
            description="Share of turns that produced no actions at all.",
        ),
    ),
}

#: Flattened components, in a stable order.
COMPONENTS: tuple[Component, ...] = tuple(
    component for group in COMPONENT_GROUPS.values() for component in group
)


def _validate_weights() -> None:
    total = sum(component.weight for component in COMPONENTS)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(
            f"{COMPOSITE_SCORE_VERSION} weights must sum to 1.0, got {total:.6f}"
        )


_validate_weights()


@dataclass(frozen=True)
class CompositeResult:
    """A composite score with its full working shown."""

    version: str
    score: float
    #: Per-component normalised value and weighted contribution.
    breakdown: tuple[dict[str, Any], ...]
    group_scores: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "score": self.score,
            "breakdown": list(self.breakdown),
            "group_scores": self.group_scores,
        }


def compute_composite(metric_values: dict[str, float]) -> CompositeResult:
    """Compute the composite from a metric dictionary.

    A missing metric contributes zero rather than being skipped, so the score
    always sits on the same 0..1 scale and a run with fewer metrics cannot look
    better than one measured in full.

    "Contributes zero" means zero *after* normalisation, not a raw value of zero.
    The difference matters: several components are inverse-transformed, so a raw
    zero is their best possible value -- an episode that failed to record
    ``decision_quality.invalid_action_rate`` at all would otherwise be scored as
    having made no mistakes.
    """
    breakdown: list[dict[str, Any]] = []
    group_scores: dict[str, float] = {}

    for group_name, components in COMPONENT_GROUPS.items():
        group_weight = sum(component.weight for component in components)
        group_total = 0.0
        for component in components:
            present = component.metric in metric_values
            raw = float(metric_values.get(component.metric, 0.0) or 0.0)
            normalised = component.normalise(raw) if present else 0.0
            contribution = normalised * component.weight
            group_total += contribution
            breakdown.append(
                {
                    "group": group_name,
                    "metric": component.metric,
                    "raw": raw,
                    "normalised": round(normalised, 6),
                    "weight": component.weight,
                    "contribution": round(contribution, 6),
                    "present": present,
                }
            )
        group_scores[group_name] = round(group_total / group_weight, 6) if group_weight else 0.0

    score = sum(entry["contribution"] for entry in breakdown)
    return CompositeResult(
        version=COMPOSITE_SCORE_VERSION,
        score=round(score, 6),
        breakdown=tuple(breakdown),
        group_scores=group_scores,
    )


def definition() -> dict[str, Any]:
    """The full, publishable definition of the composite score."""
    return {
        "version": COMPOSITE_SCORE_VERSION,
        "note": (
            "A convenience roll-up only. Objective metrics are published independently and "
            "should be preferred for any specific claim. Subjective metrics are excluded."
        ),
        "normalisation": (
            "Fixed documented anchors, not cohort percentiles, so a model's score does not "
            "change when other models are added to the leaderboard."
        ),
        "groups": {
            name: {
                "weight": round(sum(component.weight for component in components), 6),
                "components": [component.to_dict() for component in components],
            }
            for name, components in COMPONENT_GROUPS.items()
        },
    }
