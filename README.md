# OpenTTD-Bench

A deterministic, provider-independent benchmark for **long-horizon strategic
planning**. An agent runs a transport company across years of simulated time, where
each decision constrains the next, and is measured on sustained competence rather
than on solving isolated puzzles. A full suite is 22 scenarios × 5 seeds × up to 96
turns, so a model's score rests on thousands of consequential decisions rather than
on a handful of lucky ones.

The agent sees structured JSON and issues named actions. No pixels, no OCR, no
screen scraping, no free-form text interpreted by heuristics.

```bash
# No dependencies to install: the benchmark is standard library only.
python -m benchmark run --config configs/smoke.json      # a short run
python -m benchmark verify results/<run-id>              # prove it reproduces
python -m benchmark dashboard results --output-dir site  # build the leaderboard
```

## What it measures

| | |
|---|---|
| Actions | 20 explicit verbs across infrastructure, fleet, finance and admin |
| Scenarios | 22, spanning startup, recovery, expansion, competition, adverse events, terrain and network stress |
| Metrics | 143 across twelve categories; the 8 subjective ones are quarantined and reported separately |
| Providers | Anthropic, OpenAI, OpenRouter, any OpenAI-compatible local server, plus scripted mock and heuristic baselines |
| Horizon | 48-96 turns per episode; a turn is one simulated month, so four to eight years of consequences |

The full metric catalogue, action reference and scenario list are generated from the
code into [`benchmark/docs/`](benchmark/docs/) — see [metrics.md](benchmark/docs/metrics.md),
[protocol.md](benchmark/docs/protocol.md) and [scenarios.md](benchmark/docs/scenarios.md).

## The claim, and how to check it

A run reproduces **bit-for-bit** given the benchmark version, protocol version,
environment version, scenario id and version, seed, model version, inference
parameters, agent-configuration digest and prompt version. All of it is recorded in
`manifest.json`.

You do not have to take that on trust:

```bash
python -m benchmark verify results/<run-id>
# startup_classic seed 0: 48 turns, 66 actions, all state digests match
# 5/5 episodes reproduced exactly
```

`verify` re-executes every recorded action against a fresh environment at the same
seed and compares the state digest after **every turn** against the digest recorded
at the time. No model is involved, so a mismatch can only mean the environment is
non-deterministic, the recording is incomplete, or a version moved underneath it.

Two qualifications are stated plainly rather than buried: the claim is made about
the shipped reference simulator (real OpenTTD is deterministic per binary but not
across builds — see [openttd-setup.md](benchmark/docs/openttd-setup.md)), and model
sampling is not under the benchmark's control, which is why multi-seed aggregation
is mandatory rather than optional. Details in
[reproducibility.md](benchmark/docs/reproducibility.md).

## Running against a real model

Keys come from the environment; no config file ever contains one.

```bash
export ANTHROPIC_API_KEY=...
python -m benchmark run --config configs/anthropic-opus.json

export OPENAI_API_KEY=...
python -m benchmark run --config configs/openai-gpt.json

# Any OpenAI-compatible server (vLLM, llama.cpp, Ollama, TGI, SGLang, LM Studio)
python -m benchmark run --config configs/local-vllm.json
```

If a run asks for an inference parameter the model does not accept — several current
frontier models reject `temperature` and `top_p` outright — the run **fails before
it starts** rather than dropping the parameter and recording a setting that had no
effect. See [providers.md](benchmark/docs/providers.md).

## Reading results honestly

Every run writes `report.html` (static, self-contained) and `run_summary.json`
(machine-readable, including raw per-episode metric values so anyone can derive
their own analysis).

Three editorial rules are enforced by the tooling, not left to the reader:

- **No single-seed score.** A one-seed figure is labelled as a sample of one map,
  with no variance estimate, and must not be quoted as a model score.
- **No composite without its constituents.** `CompositeScore-v1` is a transparent
  weighted sum of normalised metrics with fixed, documented anchors — not cohort
  percentiles, so adding a model to the leaderboard never changes anyone else's
  score. Its per-group breakdown travels with it everywhere it is published.
- **No subjective metric next to an objective one.** The eight heuristic
  "human-like" metrics are computed, published, and kept in their own section.

Scoring methodology: [scoring.md](benchmark/docs/scoring.md). Version policy:
[versioning.md](benchmark/docs/versioning.md).

## Separating the model from the scaffolding

A benchmark result is produced by a model *and* an agent harness, and conflating
them is the easiest way to publish a misleading number. Every run therefore records
an **agent-configuration digest** covering memory mode, memory budget, prompt
version, retry policy and action limits. The leaderboard groups by that digest and
warns when rows do not share one, because a difference across digest groups is not
attributable to the model alone.

`configs/memory-ablation-stateless.json` is the same configuration as
`configs/anthropic-opus.json` in every respect except memory mode, which is what
makes it an ablation rather than two unrelated runs.

## Baseline

```bash
python -m benchmark run --config configs/baseline.json
```

A deterministic rule-based player ships as a published floor, for two reasons.
Scores without a baseline are close to meaningless — a reader cannot otherwise tell
strategy from what any rule-follower achieves on that map. And it plays using *only
the text of the prompt*, parsing the observation back out of it, which proves the
prompt contains everything an agent needs and that there is no hidden channel. Its
strengths and weaknesses are documented candidly in
[baseline.md](benchmark/docs/baseline.md).

## Extending it

| To add… | Do this |
|---|---|
| A provider | One file in `benchmark/providers/`, one line in `_FACTORIES` |
| A scenario | One directory with `scenario.json` — no code change |
| A metric | One `@metric`-decorated function |
| An environment | One `Environment` subclass, one registry line |
| A prompt version | One directory in `benchmark/prompts/` |

The `Environment` interface is the seam that makes the architecture portable: the
runner, providers, prompts, validation, logging, metrics, replay and reporting depend
on nothing else, so targeting OpenRCT2, Simutrans or Freeciv means writing one
subclass. See [architecture.md](benchmark/docs/architecture.md).

## Layout

```
benchmark/
  core/              canonical JSON, deterministic RNG, schema validator
  env/               Environment ABC, action registry, observation vocabulary
    sim/             the reference simulator (world, economy, dynamics, engines)
    openttd/         admin-port codec, process supervision, adapter (preview)
  providers/         Provider ABC, HTTP transport, pricing, five adapters
  prompts/v1/        versioned prompt templates
  benchmark_runner/  config, memory, parsing, validation, artefacts, runner, CLI
  metrics/           registry, twelve category modules, composite, aggregation
  scenarios/<id>/    one directory per scenario
  replay/            reader, reconstruction/verification, static viewer
  dashboard/         per-run report, cross-run leaderboard, charts, CSS
  openttd/game/      the GameScript bridge (Squirrel)
  docs/              protocol, reproducibility, scoring, versioning, and more
configs/             ready-made run configurations
scripts/             fetch_openttd.sh, documentation generation
tests/               determinism, providers, actions, metrics, runner, replay, reporting
```

## Development

```bash
python -m pip install pytest        # the only development dependency
python -m pytest tests -q
python scripts/generate_reference_docs.py --check
```

The benchmark itself has **no third-party runtime dependencies** — which is why
there is a hand-written JSON-Schema subset validator, hand-rolled inline SVG charts
and a Student-t table instead of SciPy. CI asserts this by importing the package
with nothing installed.

## Status

The reference simulator (`sim`) is complete and is what the reproducibility claims
are made about. The real-OpenTTD adapter is a **preview**: the headless server,
admin-port protocol and configuration are verified against a live 14.1 build, but
the GameScript bridge's state extraction and action execution are not yet verified
end-to-end, so `OpenTTDEnvironment.reset` refuses to run without `allow_preview`.
Producing numbers that looked comparable with `sim` results but were not would be
worse than refusing. The verification table is in
[openttd-setup.md](benchmark/docs/openttd-setup.md).
