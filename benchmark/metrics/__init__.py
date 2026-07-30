"""The metric registry.

Adding a metric is one function::

    @metric("financial.final_cash", unit="GBP", description="Cash at the end.")
    def final_cash(episode: EpisodeData) -> float:
        return episode.final.financial["cash"]

Design rules, all of which follow from the brief's non-goals:

* **Deterministic.** A metric is a pure function of recorded episode data. It may
  not consult the clock, the network, or the environment. Two runs over the same
  recorded episode must produce identical numbers, which is what lets anyone
  recompute the leaderboard from the raw traces.
* **Objective by default.** Metrics tagged ``subjective=True`` are heuristics whose
  definition is a judgement call. They are computed and published, but reported in
  a separate section and excluded from the composite score.
* **Total.** Every metric returns a number for every episode. A metric that cannot
  be computed returns its documented neutral value rather than being absent, so
  aggregation never has to reason about holes.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable

from .episode import EpisodeData, TurnData

#: Metric categories, in report order.
CATEGORIES: tuple[str, ...] = (
    "financial",
    "logistics",
    "infrastructure",
    "growth",
    "efficiency",
    "robustness",
    "planning",
    "decision_quality",
    "model_behaviour",
    "exploration",
    "risk",
    "subjective",
)

MetricFn = Callable[[EpisodeData], float]


@dataclass(frozen=True)
class MetricSpec:
    """Definition of one metric."""

    name: str
    fn: MetricFn
    unit: str
    description: str
    #: Whether a larger value is better. ``None`` for metrics with no direction
    #: (counts and descriptive figures), which are reported but never scored.
    higher_is_better: bool | None
    subjective: bool

    @property
    def category(self) -> str:
        return self.name.split(".", 1)[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "unit": self.unit,
            "description": self.description,
            "higher_is_better": self.higher_is_better,
            "subjective": self.subjective,
        }


_REGISTRY: dict[str, MetricSpec] = {}


def metric(
    name: str,
    *,
    unit: str = "",
    description: str = "",
    higher_is_better: bool | None = True,
    subjective: bool = False,
) -> Callable[[MetricFn], MetricFn]:
    """Register a metric function under ``name``."""

    def decorator(fn: MetricFn) -> MetricFn:
        category = name.split(".", 1)[0]
        if category not in CATEGORIES:
            raise ValueError(
                f"metric {name!r} has unknown category {category!r}; "
                f"expected one of {CATEGORIES}"
            )
        if name in _REGISTRY:
            raise ValueError(f"metric {name!r} is already registered")
        _REGISTRY[name] = MetricSpec(
            name=name,
            fn=fn,
            unit=unit,
            description=description or (fn.__doc__ or "").strip().split("\n")[0],
            higher_is_better=higher_is_better,
            subjective=subjective,
        )
        return fn

    return decorator


#: Modules that register metrics. Imported once on first use.
_MODULES: tuple[str, ...] = (
    "financial",
    "logistics",
    "infrastructure",
    "growth",
    "efficiency",
    "robustness",
    "planning",
    "decision_quality",
    "model_behaviour",
    "exploration",
    "risk",
    "subjective",
)

_loaded = False


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    # Set the flag first: the metric modules import this package, and a partially
    # initialised import must not re-enter this function.
    _loaded = True
    for module in _MODULES:
        importlib.import_module(f".{module}", __name__)


def registry() -> dict[str, MetricSpec]:
    """Every registered metric, keyed by name."""
    _ensure_loaded()
    return dict(_REGISTRY)


def metric_names() -> list[str]:
    _ensure_loaded()
    return sorted(_REGISTRY)


def objective_metric_names() -> list[str]:
    _ensure_loaded()
    return sorted(name for name, spec in _REGISTRY.items() if not spec.subjective)


def compute(episode: EpisodeData, *, names: list[str] | None = None) -> dict[str, float]:
    """Compute metrics for one episode.

    A metric that raises is recorded as ``0.0`` rather than aborting the run: a
    broken metric must not destroy an expensive episode's results. The failure is
    surfaced through :func:`compute_with_errors` for the report.
    """
    values, _ = compute_with_errors(episode, names=names)
    return values


def compute_with_errors(
    episode: EpisodeData, *, names: list[str] | None = None
) -> tuple[dict[str, float], dict[str, str]]:
    """Compute metrics, returning values and any per-metric failures."""
    _ensure_loaded()
    selected = names if names is not None else sorted(_REGISTRY)
    values: dict[str, float] = {}
    errors: dict[str, str] = {}
    for name in selected:
        spec = _REGISTRY.get(name)
        if spec is None:
            errors[name] = "not registered"
            values[name] = 0.0
            continue
        try:
            result = spec.fn(episode)
        except Exception as error:  # noqa: BLE001 - deliberately broad
            errors[name] = f"{type(error).__name__}: {error}"
            values[name] = 0.0
            continue
        values[name] = _finite(result)
    return values, errors


def _finite(value: Any) -> float:
    """Coerce a metric result to a finite float.

    Metrics divide by counts that can be zero and take logs of values that can be
    zero. Rather than every function guarding separately, non-finite results are
    normalised here -- and to 0.0, never to a large sentinel, so a broken metric
    cannot masquerade as an excellent score.
    """
    import math

    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return number


def catalogue() -> list[dict[str, Any]]:
    """Machine-readable metric catalogue, published with every run."""
    _ensure_loaded()
    return [_REGISTRY[name].to_dict() for name in sorted(_REGISTRY)]


__all__ = [
    "CATEGORIES",
    "EpisodeData",
    "MetricSpec",
    "TurnData",
    "catalogue",
    "compute",
    "compute_with_errors",
    "metric",
    "metric_names",
    "objective_metric_names",
    "registry",
]
