# Architecture

```
                     ┌────────────────────────┐
                     │   BenchmarkRunner      │  episode loop, checkpoints,
                     └───────────┬────────────┘  manifest
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
┌───────────────┐      ┌──────────────────┐      ┌────────────────┐
│  OpenTTD      │      │  PromptBuilder   │      │   Provider     │
│  14.1         │      │  versioned       │      │   (ABC)        │
│  headless     │      │  templates       │      ├────────────────┤
│  + GameScript │      └──────────────────┘      │ anthropic      │
└───────┬───────┘                                │ openai         │
        │                                        │ openrouter     │
        │                                        │ codex / local  │
        │            ┌──────────────────┐        │ mock/heuristic │
        └───────────▶│ ActionValidator  │        └────────────────┘
                     │ schema, then     │
                     │ the game itself  │
                     └────────┬─────────┘
                              ▼
              ┌───────────────────────────────┐
              │ artefacts: state, prompt,     │
              │ response, actions, metrics,   │
              │ turn record, replay log       │
              └───────────────┬───────────────┘
                              ▼
              ┌──────────────────────────────────┐
              │ metrics → aggregate → headline   │
              │ → report.html / run_summary.json │
              │ → dashboard / leaderboard        │
              │ → replay viewer                  │
              └──────────────────────────────────┘
```

## There is one environment

The benchmark plays real OpenTTD 14.1 and nothing else. There was once an
`Environment` abstract base class with a reference simulator behind it, on the
theory that the architecture should generalise to other games by swapping an
adapter. It was deleted.

The theory cost more than it returned. A second implementation of a transport
game is a second set of rules that can disagree with the real one, and its
assumptions leaked into shared code — identifier types, depot semantics, the
shape of an industry record — where they broke the real path repeatedly. Every
bug of that kind was a bug in a thing nobody wanted to measure. The benchmark
measures OpenTTD, so OpenTTD is what it runs.

What survives is the *observation and action vocabulary*
(`benchmark.env.constants`, `benchmark.env.actions`): a protocol the agent speaks
in, deliberately containing names and no rules. What a cargo pays, what a tile
costs to build on, whether a route is traversable — all of it is OpenTTD's to
decide, and asking it is both cheaper and more truthful than modelling it.

## The provider seam

**`benchmark.providers.base.Provider`** is the one abstraction that remains, and
it earns its place: comparing models is the entire point, so swapping the model
has to be free. `generate`, `stream`, `cost`, `token_count`, `metadata`, plus
`capabilities` for negotiating what a model will actually accept. Adding a
provider is one file and one registry line.

## Why raw HTTP instead of vendor SDKs

The provider adapters speak HTTP directly using only the standard library. Two
load-bearing reasons:

- **Comparability.** A comparison between two models should not also be a
  comparison between two libraries' retry defaults and parameter naming. Here the
  exact bytes on the wire are in this repository, under version control, and
  recorded per turn.
- **Stability.** Request bodies built by four third-party libraries change
  behaviour on patch releases; a harness whose recorded runs must stay
  interpretable cannot absorb that.

The cost is that new vendor features need adapter changes rather than an SDK
upgrade. For a benchmark harness that is the right trade; for application code it
usually is not.

The benchmark has **no third-party runtime dependencies at all** — that is also
why there is a hand-written JSON-Schema subset validator and a Student-t table
instead of SciPy.

The one thing that rule does *not* forbid is a vendored static asset. The report
inlines Plotly's basic bundle (`benchmark/dashboard/vendor/`, MIT, 1.1MB),
because a report exists to be interrogated — zoom into a range, hover to read
every series at one turn, autoscale, export a PNG — and writing all of that badly
by hand is not a virtue. The Python package still imports and runs with nothing
installed; the report still opens from disk and fetches nothing.

## Extension points

| To add… | Do this |
|---|---|
| A provider | One file in `providers/`, one line in `_FACTORIES` |
| A scenario | One directory with `scenario.json` — no code change |
| A metric | One `@metric`-decorated function |
| A prompt version | One directory in `prompts/` |
| An action | One entry in the action registry, one case in the GameScript bridge |

External scenario packs work identically to shipped ones via
`OPENTTD_BENCH_SCENARIO_PATH`.

## Directory map

```
benchmark/
  core/              canonical JSON, deterministic RNG, schema validator
  env/               action registry, observation vocabulary, outcome types
    openttd/         admin-port codec, client, process supervision, adapter
  providers/         Provider ABC, HTTP transport, pricing, six adapters
  prompts/v1/        versioned prompt templates
  benchmark_runner/  config, memory, parsing, validation, artefacts, runner, CLI
  metrics/           registry, twelve category modules, aggregation
  scenarios/<id>/    one directory per scenario
  replay/            reader, static viewer
  dashboard/         per-run report, cross-run leaderboard, charts, CSS
  openttd/game/      the GameScript bridge (Squirrel)
  openttd/ai/        the seat AI, which exists only to found a company
  docs/              this documentation
configs/             ready-made run configurations
scripts/             fetch_openttd.sh and helpers
tests/               unit and end-to-end tests
```

## Data flow for one turn

1. `OpenTTDEnvironment.observe()` → dict
2. `PromptBuilder.build(observation, memory, feedback)` → messages
3. `Provider.generate(messages, params)` → `Completion`
4. `parse_response(text)` → `ParsedResponse` (retry with a *formatting-only* repair
   instruction on failure)
5. `ActionValidator.execute_turn(...)` → `ActionRecord` per action
6. `OpenTTDEnvironment.advance()` → `TurnReport`
7. Six artefacts written; replay line appended
8. `save_to()` writes OpenTTD's savegame, then the turn position beside it — in
   that order, so a crash between the two reads as "no checkpoint" rather than as
   a position pointing into a world that was never saved

The observation is re-read from the game after each accepted mutating action, so
an id created earlier in a turn is visible to the actions that follow it.

## How the game is driven

Vanilla OpenTTD, no patched binary. The hard constraint is that only a
**GameScript** can reach the admin port (`GSAdmin.Send` is game-script-only), and
only something in a company's context can build — but `GSCompanyMode` gives a
GameScript exactly that, and the construction classes are available to game
scripts as well as AIs. So one GameScript is the whole bridge: no AI script, no
second channel. See [openttd-setup.md](openttd-setup.md).
