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
   recorded actions and checked against the world it produced, because the model
   is not deterministic and OpenTTD's economy is not re-derivable here.
   `state_digest` is recorded as an empty string in the replay log — a deliberate
   blank rather than a hash of something nobody can check.

   This is *not* because savegames do not work. They do, and resume uses them;
   see below.

## Resume

An interrupted episode continues from OpenTTD's own savegame rather than starting
over. After every completed turn the harness asks the game to save, and records
the turn position beside it:

```
episodes/<scenario>/seed-<n>/
  checkpoint.sav      OpenTTD's savegame
  checkpoint.json     turn number, date, memory, last turn's feedback, digests
```

The savegame is written first and the JSON second, so a crash between them leaves
a savegame with no checkpoint — which reads as "no checkpoint" and restarts the
episode, rather than as a position pointing into a world that was never written.

Measured against 14.1: `rcon save` writes the file, a server started with `-g` on
it returns the same date, cash, loan and company, and the GameScript bridge
reloads with it and answers. `tests/test_openttd.py::TestLiveSavegame` is that
measurement; if it fails, resume is unsound and should be removed rather than
patched.

A checkpoint is trusted only when **all** of the following hold. Each guard exists
because, if it differed, the recorded episode would be two experiments stitched
together at the seam:

| Check | Why |
|---|---|
| Scenario digest matches | Resuming into a changed world blends two experiments |
| Agent-config digest matches | Memory mode or prompt version changing mid-episode |
| Provider-config digest matches | Same reason, for the model side |
| Benchmark and protocol version match | Metric or observation definitions may differ |
| Pinned OpenTTD version matches | A savegame from another build may load and still play differently |
| Turn limit unchanged | The agent was told a horizon; changing it mid-episode changes the task |
| Recorded turns reach the checkpoint | Otherwise there is no transcript position to pair the world with |

Turns recorded *after* the checkpoint are discarded and the replay log truncated:
they ran, but the world they produced was never saved, so they are re-played from
the world that was.

The checkpoint also carries the **previous turn's feedback block**, because that
block belongs to the *next* prompt. A resume that dropped it would send a prompt
subtly different from the one an uninterrupted run sends — and a model given a
different prompt may act differently, which is exactly what resume must not
change.

What resume does not promise is a byte-identical continuation. It cannot: the
model is re-prompted and models are not deterministic. What it promises is that
the world, scenario, harness, agent and model on the far side of the seam are the
same ones as on the near side.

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
