# Running against real OpenTTD

**Status: preview.** Real OpenTTD is the only environment the benchmark has. Read
the verification table and the two limits below before drawing conclusions from a
run.

## Verification status

| Component | Status |
|---|---|
| Headless server startup (`-D`, pinned 14.1, seeded map) | **Verified** against a real build |
| Admin-port framing and packet codec | **Verified** — handshake returns protocol version 3 |
| `SERVER_WELCOME` field decode | **Verified** — seed, map size, revision, start date all correct |
| `rcon` request/response | **Verified** — e.g. `getdate` → `Date: 1950-01-14` |
| `poll` / update subscriptions | **Verified** — `SERVER_DATE` decoded |
| `ping` / `pong` | **Verified** |
| Config required to open the admin listener | **Verified** — see the trap below |
| GameScript loads and answers | **Verified** — ping → pong over the admin port |
| Chunked JSON, both directions | **Verified** — multi-chunk state reassembles |
| State extraction, all ten sections | **Verified** — finance, map, vehicles, stations, depots, towns, industries, engines, competitors, cargo, with zero reported failures |
| Terrain paging | **Verified** — 64 rows of a 64×64 map fetched and cached in 0.4s |
| Action execution | **Verified** — all 20 verbs reach the game; stations, depot, road, loan, rename, terraform, demolish and a vehicle purchase with orders all succeeded |
| Turn advance | **Verified** — 30 in-game days per turn, state re-read afterwards |
| Map generation from scenario parameters | **Partly** — see the table below |
| A real model playing a full episode | **Verified** — parseable replies, accepted actions, plans held across turns |
| Prebuilt starting networks | **Not implemented** — five scenarios ask for one and get an empty map |
| Save and reload | **Verified** — `rcon save` writes, `-g` restores date, cash, loan and company, and the GameScript bridge comes back with it |
| Episode resume | **Works** — see [reproducibility.md](reproducibility.md#resume) |
| Determinism across builds | **Not claimed** |

`OpenTTDEnvironment.reset` **refuses to run** unless `allow_preview` is set. That
is a statement about *comparability*, not about whether the loop works: the loop
works. Two things keep results out of a leaderboard.

**1. Speed.** OpenTTD runs in real time. Measured on a dedicated server: **2.00
seconds per simulated day**, which is the game's designed rate — 74 ticks per day
at ~33 ms per tick — not a slow machine. A 30-day turn takes about a minute and a
48-turn episode about fifty minutes, before any model latency; a 22-scenario,
5-seed suite is days of wall time.

Two levers were tested and neither works:

- The `null` video driver alone paces identically, at 2.00 s/day.
- `-v null:ticks=N` genuinely does run the loop uncapped — but **the admin port
  never opens in that mode**, measured as `ECONNREFUSED` on both Linux and macOS.
  Since the benchmark drives the game entirely through that port, the speedup and
  the reachability are mutually exclusive. It is a benchmarking mode that skips
  the network loop, not a fast-forward.

Running in real time has a second consequence, which is a correctness problem
rather than a speed one: **the server does not stop while the model is thinking.**
A turn that asked for 30 days delivered 34 to 69 of them, mean 43 across three
recorded runs, because inference latency was being simulated too — so a slow
model was handed more months to earn money in than a fast one, directly inflating
the company value the benchmark reports.

The harness now holds the clock between turns, over the admin port's `rcon`, and
releases it only for the advance itself. Two facts make that workable, both
verified against 14.1 rather than assumed: a GameScript keeps running while the
game is paused, so the bridge still answers state requests and still executes
actions; and the seat AI does *not*, which is why the clock is only held once the
company exists. It needs `construction.command_pause_level = 3` — the one game
setting the harness writes — because OpenTTD otherwise refuses construction while
paused, which would refuse every action an agent takes.

What remains available: running episodes for different seeds in parallel on
separate ports and working directories, which does nothing for a single episode
but is most of the win for a multi-seed run.

**2. Scenario coverage.** The scenario set has not been exercised enough against
OpenTTD for its numbers to be published as a cross-model ranking. There is
nothing to *calibrate* -- the headline is OpenTTD's own company value, which
needs no anchors -- but the scenarios themselves still need running at scale to
show they discriminate.

## The world

There is nothing to configure. The benchmark plays the game OpenTTD sets up when
you click "New Game" and change nothing: 256x256 temperate, starting in 1950,
normal towns and industries, no competitors, GBP 100,000 of cash against a
GBP 100,000 loan with a GBP 300,000 limit. The seed is the only thing that
varies between episodes, exactly as it would be if you clicked the button twice.

The harness writes the admin listener, the scripts and the seed into
`openttd.cfg` and nothing else. There is no world description to get wrong.

It used to work the other way. Twenty-two scenarios each described a world in
their own parameters, and a translation module turned those into generator
settings. Measured against 14.1, two thirds of what they asked for had no
OpenTTD equivalent and was dropped on the way to the game -- `starting_cash` and
`starting_loan` were declared by all twenty-two and honoured by none, since
OpenTTD derives the opening balance from the loan -- and three scenarios
generated an identical map under different names, because the thing that made a
"cargo crisis" a crisis was exactly the unsupported industry-churn settings.

A world description the game does not honour describes an experiment nobody ran,
so the description went and the game decides.

## The trap that costs an afternoon

The admin listener only opens when `network.admin_password` is non-empty, and that
setting is **not** in `openttd.cfg`. It lives in a separate `secrets.cfg` in
OpenTTD's *config directory* — the directory containing the file passed to `-c`.

And `secrets.cfg` **must carry an `ini_version`**. Without a `[version]` section,
OpenTTD treats the file as pre-split legacy format and ignores the password
entirely. There is no warning: the port simply stays closed.

Working minimal setup:

```ini
; <config-dir>/secrets.cfg
[network]
admin_password = openttd-bench

[version]
ini_version = 7
```

```ini
; <config-dir>/openttd.cfg
[network]
server_admin_port = 3977
server_game_type = 0
```

A dedicated server also needs a **graphics set** even though it draws nothing —
without one it exits with `Failed to find a graphics set` before opening any port.
`scripts/fetch_openttd.sh` installs OpenGFX for this reason.

`benchmark.env.openttd.process.OpenTTDServer` writes both files correctly, and its
startup error message names this cause first, because it is nearly always the cause.

## The seat AI, and why a GameScript alone is not enough

A GameScript can build inside `GSCompanyMode` — but only if the company *exists*,
and a dedicated server with no human clients **has no companies at all**. Nothing
in the GameScript API founds one, and no console command does either: companies are
created when a client joins or when an AI starts.

So the benchmark ships a second script, `benchmark/openttd/ai/openttd_bench_seat`,
whose entire job is to found a company and then sleep forever. The GameScript acts
as that company and does all the work. It is important that the seat AI never
plays: any decision it made would be a second agent on the same company, and the
benchmark would be measuring the pair.

The harness starts it with `start_ai OpenTTD-Bench-Seat`, then **verifies over
`rcon companies` that a company appeared and retries if not** — the console write
races the server's startup and is sometimes dropped silently.

## Two more traps that cost real time

**Script names cannot contain spaces.** OpenTTD's ini reader truncates a
`[game_scripts]` key at the first space, so a script named `OpenTTD-Bench Bridge`
is looked up as `OpenTTD-Bench`, not found, and *removed from the list* — with the
only clue being a debug line. Both shipped scripts use single-token names.

**Road and rail construction need a selected type.** `GSRoad.BuildRoad` and every
station, depot and track call fail with a bare `ERR_PRECONDITION_FAILED` until
something calls `GSRoad.SetCurrentRoadType` / `GSRail.SetCurrentRailType`. The
error says nothing about the cause. The bridge selects the first available type of
each before executing any batch.

## Why a GameScript, not an AI

This is the part that is genuinely hard in unmodified OpenTTD, and the answer is not
obvious:

- `GSAdmin.Send()` is **game-script only** (`@api game` in `script_admin.hpp`). An
  AI script cannot reach the admin port at all.
- But an AI is the thing that normally controls a company and builds.
- `ScriptCompanyMode` is **also game-script only** (`@api game`), and it lets a game
  script act *as* a company. The construction classes — `ScriptRail`, `ScriptRoad`,
  `ScriptVehicle` — are `@api ai game`, available to both.

So a single GameScript can both report state over the admin port and build inside
`GSCompanyMode`. One script is the entire bridge: no AI script, no second channel,
no patched binary. The alternatives people reach for (driving an AI via `rcon`
`setting` writes, or patching the binary) are unnecessary.

## Wire protocol between harness and bridge

Both directions are chunked, because OpenTTD caps a single admin↔GameScript JSON
payload at 1450 bytes.

```
harness -> GS   {"t":"chunk","i":<index>,"n":<total>,"d":"<fragment>"}
GS -> harness   {"t":"chunk","seq":<n>,"i":<index>,"n":<total>,"d":"<fragment>"}
```

Reassembled commands:

| Command | Reply |
|---|---|
| `{"cmd":"ping"}` | `{"t":"pong"}` |
| `{"cmd":"state"}` | `{"t":"state", ...}` |
| `{"cmd":"actions","batch":[...]}` | `{"t":"results","results":[...]}` |
| `{"cmd":"advance","days":30}` | `{"t":"advanced","date":...}` |

Squirrel has no JSON library, so `main.nut` hand-writes encoding and a minimal
reader for exactly this grammar. Actions the bridge does not implement are reported
back as failures rather than treated as successes.

## Setup

```bash
scripts/fetch_openttd.sh
# Linux
export OPENTTD_BINARY=.cache/openttd/openttd-14.1-linux-generic-amd64/openttd
# macOS
export OPENTTD_BINARY=.cache/openttd/openttd-14.1-macos-universal/OpenTTD.app/Contents/MacOS/openttd

python -m benchmark run \
  --provider heuristic --model heuristic-v1 --thinking none \
  --scenario default --seed 0 --turns 5
```

The binary is found automatically under `.cache/openttd` on both platforms;
`OPENTTD_BINARY` is only needed for a build kept elsewhere.

## When a run dies partway

Re-run the same command. Episodes that finished are skipped, and an episode that
was interrupted continues from its last checkpoint rather than replaying — which
matters, because a turn costs about a minute of wall clock. The run id is derived
from the configuration, so the same command lands in the same directory and finds
its own work.

```bash
python -m benchmark run --config configs/openttd-codex.json
# [3/5] default seed 2: resuming from turn 31 of 48 (1952-08-01)
```

`--no-resume` replays everything from scratch. A checkpoint is also discarded
automatically, with a line saying why, if the scenario, harness, agent, model or
pinned OpenTTD version has changed since it was written — continuing across any
of those would stitch two experiments together.

## What is left

1. **Running the scenario set at scale against OpenTTD**, to show it
   discriminates between models rather than between maps.
2. **Prebuilt starting networks.** Five scenarios describe a company that already
   has one, and none of them get it, so they currently test the same thing as
   `default`. Now that savegames are known to work, the clean route is to
   build each starting network once through ordinary actions, save it, and ship
   the `.sav` as the scenario's starting state — which also guarantees the start
   is a state the agent itself could have reached.
3. **Running seeds in parallel.** The only speed lever that survived testing.
4. **Station catchment areas.** The bridge reports waiting cargo and per-cargo
   ratings, but not which industries and towns each station covers, so an agent
   must infer coverage from distance.
5. **Wiring `recent_events` to real game events** (industry closures, breakdowns);
   today the list is empty rather than wrong, but it is empty.
