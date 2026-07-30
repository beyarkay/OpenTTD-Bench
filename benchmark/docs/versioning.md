# Versioning policy

Anything that can change a recorded number carries a version string. All of them
live in `benchmark/version.py` and are embedded in every run's `manifest.json`.

| Version | Bump when |
|---|---|
| `BENCHMARK_VERSION` | The harness changes in a way that can alter results: the runner loop, validation, metric definitions, aggregation. |
| `PROTOCOL_VERSION` | The observation schema or the action schema changes, additively or otherwise. |
| `DEFAULT_PROMPT_VERSION` | The default prompt template family changes. Old families stay in the tree. |
| `COMPOSITE_SCORE_VERSION` | Any composite weight, anchor or transform changes. |
| `OPENTTD_PINNED_VERSION` | The pinned OpenTTD release changes. This invalidates comparisons: OpenTTD's economy, map generator and pathfinder are all free to change between releases. |
| Scenario `version` | A scenario's parameters or goal change. Per-scenario, so one scenario's change does not invalidate the others. |

Two digests are computed rather than declared, because they must reflect the actual
configuration rather than someone's memory of it:

- **`agent_config_digest`** — a hash of the complete agent configuration: memory
  mode and budget, prompt version, retry policy, action cap, feedback setting. The
  leaderboard groups by it. This is the mechanism for the brief's requirement that
  agent scaffolding be versioned and reported alongside every result, so model
  capability can be separated from harness design.
- **`provider_config_digest`** — a hash of the provider's metadata: endpoint, API
  version, capabilities, pricing block.

## Compatibility rules

**Results are comparable** only within the same `BENCHMARK_VERSION`,
`PROTOCOL_VERSION`, `OPENTTD_PINNED_VERSION` and `CompositeScore` version. The
dashboard detects and warns about mixed versions rather than silently ranking across
them.

The OpenTTD version is not a formality. A point release that retunes cargo payment
or town growth moves every score in the same direction, which looks exactly like a
model improving. Pinning it and refusing to rank across it is the only defence.

**A run directory holds one version.** The run id embeds the config digest, so a
different configuration lands elsewhere. The remaining case — the same configuration
under a different benchmark or protocol version — is detected at startup and
refused, because mixing those results would misrepresent both.

**Old prompt versions are never deleted.** They live in
`benchmark/prompts/<version>/`, so a historical run can be re-rendered exactly.

**Scenarios are append-only in spirit.** Prefer adding a new scenario id to changing
an existing one. When a change is genuinely necessary, bump the scenario's `version`;
the loader refuses to replay a recording whose scenario digest no longer matches, so
a silent change cannot corrupt a comparison.

## Deprecation

A metric is never removed, because removing it would silently change the composite
and break historical comparison. If a metric is found to be wrong:

1. Add a corrected metric under a new name.
2. Mark the old one's description as superseded, keeping it computed.
3. Move the composite to the new metric in a new `CompositeScore` version.

The same applies to scenarios: retire by removing from the default suites, not by
deleting the directory.
