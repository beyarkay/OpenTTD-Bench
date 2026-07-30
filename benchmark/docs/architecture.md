# Architecture

```
                     ┌────────────────────────┐
                     │   BenchmarkRunner      │  episode loop, resume, manifest
                     └───────────┬────────────┘
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
┌───────────────┐      ┌──────────────────┐      ┌────────────────┐
│  Environment  │      │  PromptBuilder   │      │   Provider     │
│  (ABC)        │      │  versioned       │      │   (ABC)        │
├───────────────┤      │  templates       │      ├────────────────┤
│ sim           │      └──────────────────┘      │ anthropic      │
│ openttd       │                                │ openai         │
└───────┬───────┘                                │ openrouter     │
        │                                        │ local          │
        │            ┌──────────────────┐        │ mock/heuristic │
        └───────────▶│ ActionValidator  │        └────────────────┘
                     │ schema/semantic/ │
                     │ environment      │
                     └────────┬─────────┘
                              ▼
              ┌───────────────────────────────┐
              │ artefacts: state, prompt,     │
              │ response, actions, metrics,   │
              │ turn record, replay, checkpoint│
              └───────────────┬───────────────┘
                              ▼
              ┌──────────────────────────────────┐
              │ metrics → aggregate → composite  │
              │ → report.html / run_summary.json │
              │ → dashboard / leaderboard        │
              │ → replay verify / viewer         │
              └──────────────────────────────────┘
```

## The two seams

Everything else follows from getting these right.

**`benchmark.env.base.Environment`** is what makes the benchmark generalise.
Everything above it — runner, providers, prompts, validation, logging, replay,
metrics, reporting — depends only on this interface. Porting to OpenRCT2, Simutrans,
Freeciv or a bespoke simulator means writing one subclass. Six methods:

| Method | Contract |
|---|---|
| `reset(scenario, seed)` | Documented starting state; returns the first observation |
| `observe()` | Current observation as a JSON-safe dict |
| `apply(action)` | Execute one schema-valid action; return an `ActionOutcome` |
| `advance()` | Advance exactly one turn; return a `TurnReport` |
| `snapshot()` / `restore()` | Exact round-trip checkpoint — what makes resume safe |
| `version_info()` | Versions merged into the manifest |

Observations are plain dicts, never objects, so a recorded run can be re-prompted
without the environment present.

**`benchmark.providers.base.Provider`** is what makes it provider-independent.
`generate`, `stream`, `cost`, `token_count`, `metadata`, plus `capabilities` for
negotiating what a model will actually accept. Adding a provider is one file and one
registry line.

## Why raw HTTP instead of vendor SDKs

The provider adapters speak HTTP directly using only the standard library. Two
load-bearing reasons:

- **Reproducibility.** "Bit-for-bit reproducible given a pinned benchmark version"
  cannot hold if request bodies are built by four third-party libraries whose patch
  releases change defaults, retry behaviour or parameter names. Here the exact bytes
  on the wire are in this repository, under version control, and recorded per turn.
- **Uniformity.** The adapters differ only where the APIs genuinely differ, so a
  comparison between two models is not also a comparison between two libraries'
  retry defaults.

The cost is that new vendor features need adapter changes rather than an SDK upgrade.
For a benchmark harness that is the right trade; for application code it usually is
not.

The benchmark has **no third-party runtime dependencies at all** — that is also why
there is a hand-written JSON-Schema subset validator, hand-rolled inline SVG charts,
and a Student-t table instead of SciPy.

## Extension points

| To add… | Do this |
|---|---|
| A provider | One file in `providers/`, one line in `_FACTORIES` |
| A scenario | One directory with `scenario.json` — no code change |
| A metric | One `@metric`-decorated function |
| An environment | One `Environment` subclass, one registry line |
| A prompt version | One directory in `prompts/` |

External scenario packs work identically to shipped ones via
`OPENTTD_BENCH_SCENARIO_PATH`.

## Directory map

```
benchmark/
  core/              canonical JSON, deterministic RNG, schema validator
  env/               Environment ABC, action registry, observation vocabulary
    sim/             the reference simulator (world, economy, dynamics, engines)
    openttd/         admin-port codec, client, process supervision, adapter
  providers/         Provider ABC, HTTP transport, pricing, five adapters
  prompts/v1/        versioned prompt templates
  benchmark_runner/  config, memory, parsing, validation, artefacts, runner, CLI
  metrics/           registry, twelve category modules, composite, aggregation
  scenarios/<id>/    one directory per scenario
  replay/            reader, reconstruction/verification, static viewer
  dashboard/         per-run report, cross-run leaderboard, charts, CSS
  openttd/game/      the GameScript bridge (Squirrel)
  openttd/ai/        the seat AI, which exists only to found a company
  docs/              this documentation
configs/             ready-made run configurations
scripts/             fetch_openttd.sh and helpers
tests/               unit and end-to-end tests
```

## Data flow for one turn

1. `Environment.observe()` → dict
2. `PromptBuilder.build(observation, memory, feedback)` → messages
3. `Provider.generate(messages, params)` → `Completion`
4. `parse_response(text)` → `ParsedResponse` (retry with a *formatting-only* repair
   instruction on failure)
5. `ActionValidator.execute_turn(...)` → `ActionRecord` per action
6. `Environment.advance()` → `TurnReport`
7. Six artefacts written; replay line appended; checkpoint written

The observation is re-read from the environment after each accepted mutating action,
so semantic checks within a turn see current state rather than a stale world.
