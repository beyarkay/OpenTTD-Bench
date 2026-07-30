# Reproducibility

## The claim, stated precisely

The benchmark does **not** claim bit-for-bit reproducible episodes. It cannot, and
saying otherwise would be the most damaging kind of false advertising for a
measurement tool.

What it does claim: **everything on the harness side is fixed and recorded**, so
that when two runs differ, the difference is attributable to the model or to
OpenTTD rather than to the harness having quietly changed. Every run records the
tuple:

```
(benchmark version, protocol version, OpenTTD pinned version,
 scenario id + version + digest, seed, model version, inference parameters,
 agent configuration digest, prompt version + template digest)
```

in `manifest.json`.

Three honest qualifications, stated up front rather than buried:

1. **OpenTTD is deterministic for a given binary, not across builds.** The same
   seed on the same 14.1 build on the same platform generates the same map. A
   different build, platform or point release may not. The pinned version is
   recorded so a mismatch is visible.
2. **Model sampling is not under the benchmark's control.** Given identical inputs
   a provider may still return different output. This is why multi-seed
   aggregation is mandatory rather than optional: a single episode is an anecdote.
3. **There is no episode replay.** An episode cannot be re-executed from its
   recorded actions to check that the world agrees, because that would need a
   portable savegame and OpenTTD has none. `state_digest` is recorded as an empty
   string in the replay log — a deliberate blank rather than a hash of something
   that cannot be checked.

## What is enforced

**Canonical JSON.** Every artefact is written through `benchmark.core.jsonio`,
which sorts keys, quantises floats to six decimals, collapses `-0.0`, and refuses
non-finite values. Python's default JSON output leaks dict insertion order and
float repr differences into the bytes; this does not. There are no exceptions —
nothing written here is ever read back to continue a simulation from.

**Stable iteration.** Every loop that can affect results iterates in sorted id
order, never dict order, so behaviour cannot depend on insertion history.

**No wall-clock, no host dependence in scoring.** Nothing in the metrics reads the
clock, the network or the environment. Host details are recorded in the manifest
for cost and latency context only.

**Atomic writes.** Artefacts are written to a temp file and renamed, so any file
that exists on disk is complete. That is what lets `episode.json`'s presence mean
"this episode finished" — which is how a multi-seed run picks up after a crash
without replaying the seeds it already has. Episodes themselves always start over;
a half-finished one is discarded.

**Scenario digests.** A scenario's digest covers everything that shapes the
episode and excludes prose. Renaming a scenario does not invalidate recorded runs;
changing its parameters does.

## What the scenario asked for, and what it got

OpenTTD's map generator does not honour every parameter a scenario can express.
The adapter records the ones it cannot in `version_info` as
`unhonoured_scenario_params`, so a run states what it asked for and did not get
instead of appearing to have run a world it did not. See
[openttd-setup.md](openttd-setup.md) for the measured behaviour of each knob.

The load-bearing case: five scenarios ask for a **prebuilt network**
(`bankruptcy_recovery`, `bankruptcy_recovery_hard`, `expansion_profitable`,
`expansion_under_pressure`, `late_game`). OpenTTD has no way to seed one and the
adapter has no build-out phase, so those episodes currently begin from an empty
map like every other scenario. They should not be read as testing recovery or
expansion until that is fixed.

## Inference parameters are not universally pinnable

This deserves its own section because it is a real constraint that a benchmark
claiming any kind of reproducibility must not paper over.

Several current frontier models **reject** `temperature`, `top_p` and `top_k`
outright, and reject fixed thinking-token budgets. So "pin the temperature to 0"
is not available as a universal determinism lever.

The benchmark's response:

- `InferenceParams.temperature` defaults to `None`, meaning *do not send this
  parameter* — which is materially different from sending zero. Recording `None` is
  an honest statement that decoding was left at the provider's default.
- Each provider adapter declares its `ProviderCapabilities`. If a run asks for a
  parameter the model cannot accept, the run **fails before it starts** rather than
  dropping the parameter silently. A manifest that recorded `temperature=0.0` for a
  model that ignored it would misrepresent the run.
- The report says explicitly when a model rejects sampling parameters, rather than
  showing a blank and letting the reader assume a default was pinned.

## Versioning what changes results

See [versioning.md](versioning.md). The short version: anything that can change a
recorded number has a version string, and changing it is a version bump.
