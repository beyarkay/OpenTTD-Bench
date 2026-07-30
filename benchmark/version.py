"""Single source of truth for every version string the benchmark pins.

Determinism contract: a run is reproducible bit-for-bit given the tuple
``(BENCHMARK_VERSION, PROTOCOL_VERSION, environment version, scenario version,
seed, model version, inference parameters, agent config hash)``.

Bumping rules live in ``benchmark/docs/versioning.md``.
"""

from __future__ import annotations

#: Version of the benchmark harness as a whole. Bump on any change that can
#: alter recorded results (runner loop, validation, metric definitions).
BENCHMARK_VERSION = "0.1.0"

#: Version of the agent-facing wire protocol: the observation schema and the
#: action schema. Bump on any additive or breaking change to either.
PROTOCOL_VERSION = "1"

#: Version of the prompt template family used by default.
DEFAULT_PROMPT_VERSION = "v1"

#: Version of the default composite score formula.
COMPOSITE_SCORE_VERSION = "CompositeScore-v1"

#: OpenTTD release the ``openttd`` environment adapter is pinned against.
OPENTTD_PINNED_VERSION = "14.1"

#: Version of the deterministic reference simulator. Bump on any change to the
#: simulation rules, because it invalidates previously recorded episodes.
SIM_VERSION = "1.0.0"


def version_manifest() -> dict[str, str]:
    """Return every pinned version, for embedding in run manifests."""
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "prompt_version": DEFAULT_PROMPT_VERSION,
        "composite_score_version": COMPOSITE_SCORE_VERSION,
        "openttd_pinned_version": OPENTTD_PINNED_VERSION,
        "sim_version": SIM_VERSION,
    }
