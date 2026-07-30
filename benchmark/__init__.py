"""OpenTTD-Bench: a deterministic, provider-independent long-horizon LLM benchmark.

The public surface is deliberately small. Everything else is reachable through the
subpackages, which are organised by responsibility:

* :mod:`benchmark.env` -- environment adapters (the reference simulator, OpenTTD)
* :mod:`benchmark.providers` -- model adapters behind one interface
* :mod:`benchmark.prompts` -- versioned prompt templates
* :mod:`benchmark.benchmark_runner` -- configuration, the episode loop, validation
* :mod:`benchmark.metrics` -- the metric registry, composite score and aggregation
* :mod:`benchmark.scenarios` -- versioned scenario definitions
* :mod:`benchmark.replay` -- replay reading, verification and the viewer
* :mod:`benchmark.dashboard` -- static reports and the leaderboard
"""

from __future__ import annotations

from .version import (
    BENCHMARK_VERSION,
    COMPOSITE_SCORE_VERSION,
    PROTOCOL_VERSION,
    SIM_VERSION,
    version_manifest,
)

#: Conventional alias for :data:`BENCHMARK_VERSION`, so tooling that expects
#: ``package.__version__`` finds the same single source of truth.
__version__ = BENCHMARK_VERSION

__all__ = [
    "BENCHMARK_VERSION",
    "__version__",
    "COMPOSITE_SCORE_VERSION",
    "PROTOCOL_VERSION",
    "SIM_VERSION",
    "version_manifest",
]
