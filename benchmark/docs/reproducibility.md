# Reproducibility

## The claim, stated precisely

A run is reproducible **bit-for-bit** given the tuple:

```
(benchmark version, protocol version, environment version,
 scenario id + version, seed, model version, inference parameters,
 agent configuration digest, prompt version + template digest)
```

Every element of that tuple is recorded in `manifest.json` for every run. Two runs
that agree on all of it produce identical bytes in every recorded artefact.

Two honest qualifications, stated up front rather than buried:

1. **The claim holds for the `sim` environment.** Real OpenTTD is deterministic for
   a given binary, but not across builds, platforms or point releases, and its
   savegames are not portable. That is precisely why the benchmark ships its own
   reference environment; see [openttd-setup.md](openttd-setup.md).
2. **Model sampling is not under the benchmark's control.** Given identical inputs
   a provider may still return different output. What the benchmark guarantees is
   that *everything on its side* is fixed and recorded, so any variation is
   attributable to the model rather than to the harness. This is why multi-seed
   aggregation is mandatory rather than optional.

## How it is enforced

**Canonical JSON.** Every artefact is written through `benchmark.core.jsonio`,
which sorts keys, quantises floats to six decimals, collapses `-0.0`, and refuses
non-finite values. Python's default JSON output leaks dict insertion order and
float repr differences into the bytes; this does not.

With one deliberate exception: **checkpoints are written at full float precision**
(`quantise=False`). Quantising is right for an artefact that will be *compared* and
wrong for one that will be *fed back into the simulator* — a station rating rounded
in the seventh decimal changes the town growth it drives, and every turn after the
resume drifts. This was found by a test that resumed a pre-built scenario and
compared per-turn digests, and it is the reason that test exists.

**Explicit RNG.** The simulator uses SplitMix64 (`benchmark.core.rng`), not
`random`. It is identical on every platform and CPython version, its whole state is
one 64-bit integer (so it checkpoints cleanly), and it is *splittable*: each
subsystem draws from a labelled sub-stream, so adding a draw in one subsystem
cannot shift the numbers another sees. That is what lets scenarios be added without
invalidating recorded episodes for existing ones.

**Stable iteration.** Every loop that can affect results iterates in sorted id
order, never dict order, so behaviour cannot depend on insertion history.

**No wall-clock, no host dependence.** Nothing in the simulation or the metrics
reads the clock, the network, or the environment. Host details are recorded in the
manifest for cost and latency context only; a determinism test asserts results do
not depend on them.

**Atomic writes.** Artefacts are written to a temp file and renamed, so any file
that exists on disk is complete. Resume can therefore trust file presence.

## Verifying it yourself

```bash
python -m benchmark verify results/<run-id>
```

This re-executes each episode's recorded accepted actions against a fresh
environment at the same seed and compares the state digest after **every turn**
against the digest recorded at the time. No model is involved, so a mismatch can
only mean the environment is non-deterministic, the recorded actions are
incomplete, or a version changed underneath the recording.

```
startup_classic seed 0: 48 turns, 66 actions, all state digests match
...
5/5 episodes reproduced exactly
```

`--lenient` compares digests only. The default additionally requires that every
action accepted originally is accepted again, which catches an environment change
that leaves the observable digest alone while altering what is permitted.

## Resume

An interrupted run resumes without invalidating determinism. A checkpoint is
trusted only when **all** of the following hold:

| Check | Why |
|---|---|
| Scenario digest matches | Resuming into a changed world blends two experiments |
| Agent-config digest matches | Memory mode or prompt version changing mid-episode |
| Provider-config digest matches | Same reason, for the model side |
| Benchmark and protocol version match | Metric or observation definitions may differ |
| The world snapshot's turn equals `turns_completed` | The snapshot describes the turn it was taken at; pairing it with a different transcript position would silently replay the wrong number of turns |
| Recorded turns ≥ `turns_completed` | If the artefacts for the checkpointed turn are gone, no position can be paired with the snapshot, so the episode restarts |

On resume, turn directories recorded *after* the checkpoint are discarded and the
replay log is truncated to the checkpointed turn: those turns ran, but the world
they produced was never checkpointed, so they are re-run. The on-disk record
therefore always describes exactly one coherent episode.

The checkpoint also carries the **previous turn's feedback block**, because that
block belongs to the *next* prompt. A resume that dropped it would send a prompt
subtly different from the one the uninterrupted run sent — and a model given a
different prompt may act differently, which is exactly what resume must not change.
This was a real bug, caught by comparing the four token-accounting metrics between
a straight-through and a resumed episode.

A resumed episode produces the same metrics and the same per-turn state digests as
one that ran straight through. There are tests for both, and they compare digests
rather than only metrics, because equal metrics can hide a diverged world.

## Inference parameters are not universally pinnable

This deserves its own section because it is a real constraint that a benchmark
claiming reproducibility must not paper over.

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
