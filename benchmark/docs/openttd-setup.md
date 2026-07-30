# Running against real OpenTTD

**Status: preview.** Read the verification table before drawing conclusions from
this environment.

## Why the benchmark ships its own environment too

Real OpenTTD is deterministic for a given binary, but not across builds, platforms
or point releases, and its savegames are not portable. A benchmark whose headline
claim is bit-for-bit reproducibility needs at least one environment whose results
reproduce from source on any machine — hence the reference simulator (`sim`), which
is what the reproducibility claims are made about.

The real adapter exists so those claims can be checked against the actual game, and
so the architecture's central promise is demonstrated rather than asserted: swapping
the environment changes nothing above `benchmark.env.base.Environment`.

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
| Checkpoint / resume | **Not implemented** — savegames are not portable |
| Determinism across builds | **Not claimed** — see below |

`OpenTTDEnvironment.reset` still **refuses to run** unless `allow_preview` is set,
and that is now a statement about *comparability* rather than about whether the
loop works. Two things keep this environment out of published results:

1. **Speed.** OpenTTD runs in real time. Measured on a dedicated server: **2.00
   seconds per simulated day** (5 days in 10.0s), which is the game's designed
   rate — 74 ticks per day at ~33 ms per tick — not a slow machine. So a 30-day
   turn takes about a minute and a 96-turn episode over an hour, before any model
   latency; a 22-scenario, 5-seed suite is days of wall time. The reference
   simulator runs the same episode in under a second.

   The `null` video driver alone does **not** help: measured at the same 2.00
   s/day. There is one promising lead, not yet usable: `-v null:ticks=N` runs the
   game loop uncapped and then exits, and a 200,000-tick run simulated roughly
   2,700 days in about 20 seconds of wall time — some two orders of magnitude
   faster. It is not adopted here because the admin connection did not survive
   against that server in testing, and because an uncapped loop would keep
   simulating while the model thinks, destroying turn boundaries. Making it work
   would mean pausing between turns (`rcon pause` does hold the date) and
   budgeting ticks for the whole episode up front. That is the shape of a real
   fix, and it is unfinished.
2. **Determinism.** Reproducibility here is only ever "same binary, same platform",
   which is weaker than what the benchmark claims elsewhere, and savegames are not
   portable so resume cannot work.

Neither is a bug to be fixed; they are why `sim` exists.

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
export OPENTTD_BINARY=.cache/openttd/openttd-14.1-linux-generic-amd64/openttd

python -m benchmark run --environment openttd \
  --provider heuristic --model heuristic-v1 --thinking none \
  --scenario startup_classic --seed 0 --turns 5
```

## What is left

1. Savegame-based checkpointing, with an explicit statement that resume is only
   valid within one binary and one platform.
2. Station catchment areas: the bridge reports waiting cargo and per-cargo ratings,
   but not which industries and towns each station covers, so an agent must infer
   coverage from distance.
3. A way to run faster than real time. Without it this environment is for
   verification, not for measurement.
4. Wiring `recent_events` to real game events (industry closures, breakdowns);
   today the list is empty rather than wrong, but it is empty.
