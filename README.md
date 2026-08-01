# OpenTTD-Bench

A provider-independent benchmark for **long-horizon strategic planning**, played
against **real OpenTTD 14.1**. An agent runs a transport company across years of
simulated time, where each decision constrains the next, and is measured on
sustained competence rather than on solving isolated puzzles.

The agent sees structured JSON and issues named actions. No pixels, no OCR, no
screen scraping, no free-form text interpreted by heuristics.

![A route built by gpt-5.6-sol: two stations, the road between them and trucks
running on it](docs/images/built-route.png)

*Above: what `gpt-5.6-sol` had built by month 27 of one episode — a forest, a
sawmill, a road it routed around a lake and over an inlet, and its trucks working
the line. The agent never saw this picture; it played from JSON. OpenTTD rendered
it afterwards from the episode's savegame.*

There is no reference simulator and no environment abstraction. The benchmark
drives an unmodified, headless OpenTTD through its admin port via a GameScript
bridge, and OpenTTD decides what is legal — a rejected action comes back in the
game's own words, not a harness pre-check's. A second implementation of a
transport game would be a second set of rules that can disagree with the one that
actually decides, which is a bug factory in a thing nobody wants to measure.

```bash
# No dependencies to install: the benchmark is standard library only.
scripts/fetch_openttd.sh                                 # the pinned game + graphics
python -m benchmark run --config configs/smoke.json      # a short run
python -m benchmark dashboard results --output-dir site  # build the leaderboard
```

**Status: preview.** The loop is closed and verified — real models play full
episodes, actions reach the game, turns advance, and three models have now played
it end to end. What is not done is running enough episodes to rank anything, so
the numbers below are a first look rather than a cross-model ranking, and
`allow_preview` must be set to run at all. See
[openttd-setup.md](benchmark/docs/openttd-setup.md).

## What it measures

| | |
|---|---|
| Actions | 20 explicit verbs across infrastructure, fleet, finance and admin |
| The world | Whatever OpenTTD sets up for a new game — 256×256 temperate, 1950, no competitors. The seed is the only thing that varies |
| Metrics | 140 across twelve categories; the 7 subjective ones are quarantined and reported separately |
| Providers | Anthropic, OpenAI, OpenRouter, Codex CLI, any OpenAI-compatible local server, plus scripted mock and heuristic baselines |
| Horizon | 48-96 turns per episode; a turn is one simulated month, so four to eight years of consequences |

OpenTTD runs in real time — about **2.0 seconds per simulated day**, so roughly a
minute per turn — and no way around that survived testing (`-v null:ticks=N` runs
uncapped but never opens the admin port). Budget accordingly: an episode is
comparable to the wall time of a long build.

Real time also means the game does not stop while a model is thinking, and it
used not to: a turn that asked for 30 days delivered 34 to 69, so a slow model was
handed more months to earn money in than a fast one. The harness now **holds the
clock between turns** and releases it only for the advance, which is why a turn is
a month rather than a month plus one inference.

The full metric catalogue, action reference and scenario list are generated from the
code into [`benchmark/docs/`](benchmark/docs/) — see [metrics.md](benchmark/docs/metrics.md),
[protocol.md](benchmark/docs/protocol.md) and [scenarios.md](benchmark/docs/scenarios.md).

## What is claimed, and what is not

**Not claimed: bit-for-bit reproducible episodes.** OpenTTD is deterministic for a
given binary but not across builds or platforms, and the model is not deterministic
at all, so a recorded episode cannot be re-executed and checked against the world it
produced. `state_digest` is recorded as an empty string rather than as a hash of
something nobody can verify.

**Claimed: everything on the harness side is fixed and recorded**, so when two runs
differ the difference is attributable to the model or to OpenTTD, not to the
harness having quietly moved. Every run records the benchmark version, protocol
version, pinned OpenTTD version, scenario id + version + digest, seed, model
version, inference parameters, agent-configuration digest and prompt version in
`manifest.json`. Model sampling is not under the benchmark's control either, which
is why multi-seed aggregation is mandatory rather than optional.

A run also records **what the scenario asked for and did not get**. OpenTTD's map
generator does not honour every parameter a scenario can express — it has no way to
seed a prebuilt network, for instance — and those parameters land in the manifest
as `unhonoured_scenario_params` instead of being silently dropped.

**Interrupted episodes resume** from OpenTTD's own savegame rather than starting
over, which matters when a turn costs a minute of wall clock. A checkpoint is
trusted only when the scenario, harness, agent, model and pinned OpenTTD version
all still match; any mismatch discards it and replays the episode, because the
alternative is two experiments stitched together at the seam. Details in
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

## First results

Three models, the same default world, 30-turn episodes. These are early numbers
from single-digit episode counts, not a leaderboard — read the caveats under
them, which are the more useful half.

| Model | Seeds | Company value | Cargo delivered |
|---|---|---|---|
| `gpt-5.6-luna` | 1, 2, 3 | £1, £1, £1 | 432 – 1,857 |
| `gpt-5.6-terra` | 1, 2, 3 | £90,258, £1, £1 | 2,946 – 5,128 |
| `gpt-5.6-sol` | 1 only, stopped at turn 28 | £48,181 | 5,655 |

**The headline number hides most of what happened.** OpenTTD floors company value
at £1 while debts exceed assets (`std::max<Money>(value, 1)` in
`CalculateCompanyValue`), and a company opens with a £100k loan against £100k
cash. So five of the eight episodes read £1 — including ones that built working
networks and moved thousands of units of cargo. On a 30-turn horizon the floor
swallows the difference between "built nothing" and "built a railway that has not
yet paid for itself".

**Cargo delivered separates them cleanly, and company value does not.** Every
luna episode moved less than any terra or sol episode, with no overlap. That is
the clearest evidence so far that the benchmark measures something rather than
noise — but it is also an argument that 30 turns is too short a horizon for the
headline metric to have resolved.

**One model contradicted itself on the same map.** Two `gpt-5.6-terra` episodes
on seed 1 reached £90,258 and £1. Same model, same world, opposite outcomes — the
spread within a model is currently larger than the gap between models, which is
why none of the above should be quoted as a ranking. The runner enforces this: a
single-seed figure is labelled as a sample of one map and refuses to present
itself as a score.

Compare runs, including ones still playing, with:

```bash
python -m benchmark compare results --output compare.html
```

One page, one line per episode, one colour per model, over nineteen quantities.
It also plays back a map of every episode at the same turn, captured from the
game each turn:

![The whole map as OpenTTD draws it, one pixel per
tile](docs/images/minimap-frame.png)

Honest limitation on that replay: it is `screenshot minimap`, the only picture a
headless server will draw, at one pixel per tile. Stations show as single pixels
and roads do not show at all — measured, by building 41 road tiles and finding
that none of them moved a pixel.

## Reading results honestly

Every run writes `report.html` (static, self-contained) and `run_summary.json`
(machine-readable, including raw per-episode metric values so anyone can derive
their own analysis).

Three editorial rules are enforced by the tooling, not left to the reader:

- **No single-seed score.** A one-seed figure is labelled as a sample of one map,
  with no variance estimate, and must not be quoted as a model score.
- **No invented score.** The headline is `financial.company_value` — what OpenTTD
  says the company is worth. There was a weighted composite over sixteen
  normalised metrics; it was removed, because every weight and anchor in it was a
  judgement this benchmark had no standing to make. The other 140 metrics are
  published as description, not score.
- **No subjective metric next to an objective one.** The seven heuristic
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
| An action | One entry in the action registry, one case in the GameScript bridge |
| A prompt version | One directory in `benchmark/prompts/` |

The `Provider` interface is the one abstraction that earns its place: comparing
models is the point, so swapping the model has to be free. There is deliberately
no environment interface. See [architecture.md](benchmark/docs/architecture.md).

## Layout

```
benchmark/
  core/              canonical JSON, deterministic RNG, schema validator
  env/               action registry, observation vocabulary, outcome types
    openttd/         admin-port codec, process supervision, adapter
  providers/         Provider ABC, HTTP transport, pricing, six adapters
  prompts/v1/        versioned prompt templates
  benchmark_runner/  config, memory, parsing, validation, artefacts, runner, CLI
  metrics/           registry, twelve category modules, aggregation
  scenarios/<id>/    one directory per scenario
  replay/            reader, reconstruction/verification, static viewer
  dashboard/         per-run report, cross-run leaderboard, charts, CSS
  openttd/game/      the GameScript bridge (Squirrel)
  openttd/ai/        the seat AI, which exists only to found a company
  docs/              protocol, reproducibility, scoring, versioning, and more
configs/             ready-made run configurations
scripts/             fetch_openttd.sh, documentation generation
tests/               determinism, providers, actions, metrics, runner, replay, reporting
```

## Continuous integration

`.github/workflows/ci.yml` runs six jobs on every push and pull request. Three of
them run the benchmark for real rather than only importing it:

| Job | What it actually does |
|---|---|
| `tests` | The suite on Python 3.11, 3.12 and 3.13, plus an import check with nothing installed |
| `scripted-episode` | A full pipeline run driven by `configs/ci-mock.json`, whose script deliberately contains an invalid action and an unparseable reply, then asserts both were recorded with explanations |
| `reproducibility` | A three-seed heuristic run, replayed bit-for-bit, then repeated in a fresh process and compared digest by digest |
| `live-openttd` | Downloads the pinned OpenTTD release and runs a real episode against the actual game, including the live bridge tests |
| `live-llm` | Three turns against a real Anthropic model, asserting tokens were spent and replies parsed. Skipped automatically without an `ANTHROPIC_API_KEY` secret, so it never blocks outside contributors |
| `docs` | Generated reference tables are current, schemas are valid, internal links resolve |

The provider HTTP path — response parsing, usage and cost, refusals, retries, and
a whole episode driven over HTTP — is covered by `tests/test_provider_http.py`
against a local stand-in server, so it runs without credentials. What that cannot
prove, and what a real key adds, is set out in
[providers.md](benchmark/docs/providers.md).

`scripts/check_run.py` is the shared assertion: it checks a finished run against
the guarantees the benchmark makes — six artefacts per turn, every rejection
explained, replay records aligned with turns, no aggregate without its sample
size, no metric missing, a self-contained report. "Exited zero" is not evidence
that a run recorded anything useful.

## Development

```bash
python -m pip install pytest        # the only development dependency
python -m pytest tests -q
python scripts/generate_reference_docs.py --check

# The live OpenTTD test: launches a real server and simulates a month (~1 minute).
scripts/fetch_openttd.sh
OPENTTD_BENCH_LIVE=1 python -m pytest tests/test_openttd.py -q
```

The benchmark itself has **no third-party runtime dependencies** — which is why
there is a hand-written JSON-Schema subset validator, a vendored copy of Plotly
and a Student-t table instead of SciPy. CI asserts this by importing the package
with nothing installed.

## Status

**The loop is closed and verified against a live OpenTTD 14.1 build.** The
GameScript bridge loads, all ten state sections extract cleanly, the map is read
and re-read as the agent changes it, and all 20 actions reach the game. A verified run builds two truck stations
and a depot, lays road, buys a truck with orders, renames, terraforms, demolishes,
and advances a month with the vehicle moving. Real models play full episodes
through it: parseable replies, accepted actions, plans held across turns.
`tests/test_openttd.py` runs that episode against a real server
(`OPENTTD_BENCH_LIVE=1`).

It is marked **preview** and refuses to run without `allow_preview`. Three honest
reasons, in the order they matter:

- **Too few episodes to rank anything.** Eight episodes across three models is
  not a leaderboard. Cargo delivered separates the models cleanly and company
  value does not (see [First results](#first-results)), and one model produced
  £90,258 and £1 on the same seed — the spread within a model is currently wider
  than the gap between models. This is the blocker.
- **The horizon may be too short for the headline metric.** Company value floors
  at £1 until a company clears its opening loan, and at 30 turns most episodes
  are still under it. Either episodes need to run longer or the headline needs to
  be something that has resolved by the end of one.
- **Speed.** OpenTTD runs in real time at 2.00 seconds per simulated day — the
  game's designed rate (74 ticks/day), not a slow machine — so a 48-turn episode
  takes about fifty minutes before model latency. `-v null:ticks=N` runs uncapped
  but never opens the admin port, so it cannot be used; running seeds in parallel
  is the lever that remains, and the harness supports it (per-run ports and
  working directories).

Full verification table, the measured behaviour of every map-generation setting,
and the four traps that cost the most time are in
[openttd-setup.md](benchmark/docs/openttd-setup.md).
