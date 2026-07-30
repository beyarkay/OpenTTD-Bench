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
| GameScript bridge: state extraction | **Written, not verified end-to-end** |
| GameScript bridge: action execution | **Written, not verified end-to-end** |
| Checkpoint / resume | **Not implemented** — savegames are not portable |

Because the closed loop is unverified, `OpenTTDEnvironment.reset` **refuses to run**
unless `allow_preview` is set. It would be worse to produce numbers that look
comparable with `sim` results and are not.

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

## What is needed to promote this out of preview

1. Complete `main.nut`'s state extraction: catchment, waiting cargo, station
   ratings, per-vehicle orders and cargo, engine availability, terrain.
2. Implement the remaining 13 actions in `ExecuteBatch`.
3. Map OpenTTD's cargo and vehicle type ids onto the benchmark's vocabulary.
4. Savegame-based checkpointing, with an explicit statement that resume is only
   valid within one binary.
5. An end-to-end test asserting the bridge round-trips a build and a purchase.
