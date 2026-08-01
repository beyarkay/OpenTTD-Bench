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
#:
#: 2 -- terrain gained a BLOCKED class. Before this an occupied tile was reported
#:      as ROUGH, which reads as buildable, so recorded episodes from version 1
#:      contain routes planned through towns and are not comparable with later
#:      ones.
#: 3 -- the map stopped being the whole grid. `map.terrain` is now squares of
#:      ground around the places a station can serve, and `map.terrain_changes`
#:      carries what the agent has altered. Version 2 episodes also read a map
#:      that was never re-read after a build, so they were planned against ground
#:      that had stopped existing, and are not comparable with later ones.
PROTOCOL_VERSION = "3"

#: Version of the prompt template family used by default.
DEFAULT_PROMPT_VERSION = "v1"

#: OpenTTD release the ``openttd`` environment adapter is pinned against.
OPENTTD_PINNED_VERSION = "14.1"



def version_manifest() -> dict[str, str]:
    """Return every pinned version, for embedding in run manifests."""
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "prompt_version": DEFAULT_PROMPT_VERSION,
        "openttd_pinned_version": OPENTTD_PINNED_VERSION,
    }
