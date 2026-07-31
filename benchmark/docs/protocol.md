# Benchmark protocol

This document is normative. An implementation that follows it will produce results
comparable with any other implementation at the same `PROTOCOL_VERSION`.

Current `PROTOCOL_VERSION`: **3**

## The loop

An episode is a `(scenario, seed)` pair run for a fixed number of turns. Each turn:

1. The harness reads a **structured observation** from the environment.
2. It renders a **prompt** from the observation, the agent's carried memory, and the
   previous turn's feedback.
3. The model returns a **response envelope** containing zero or more actions.
4. Each action passes **two validation gates**; accepted actions are executed
   against the environment in the order given.
5. Simulated time advances by exactly one turn.
6. Metrics are snapshotted and six artefacts are written.
7. OpenTTD saves the world and the harness records the turn beside it, making the
   episode resumable from this point.

The agent never sees pixels, never sees another company's internals, and has no
channel to the harness other than the response envelope.

## Observation

A JSON object. Fields the agent can rely on at protocol version 3:

| Field | Meaning |
|---|---|
| `protocol_version` | Always `"3"` at this version |
| `turn`, `turns_remaining`, `date`, `days_per_turn` | Position in the episode |
| `cash`, `loan`, `max_loan`, `company_value`, `net_worth` | Company finances |
| `revenue_last_turn`, `costs_last_turn`, `profit_last_turn` | Last turn's flow |
| `map` | `width`, `height`, `station_coverage`, `terrain` (squares of ground), `terrain_changes`, `terrain_codes`. A tile is `WATER`, `BLOCKED` (occupied — nothing can be built), `FLAT`, `HILLY` or `MOUNTAIN` |
| `goal` | The scenario's stated objective |
| `vehicles` | Owned fleet: `vehicle_id`, `kind`, `engine_id`, `tile`, `orders`, `cargo`, speed, reliability, age, profit, `in_depot`, `stopped` |
| `stations` | Owned stations: `station_id`, `name`, `tile`, `kinds` (a list — OpenTTD merges adjacent stops into one station), `kind` (the first), `waiting`, `ratings` |
| `depots` | Owned depots: `tile`, `kind`, `mode`. A depot has no id — `tile` is how it is named, and what `PurchaseVehicle` takes as `depot_tile` |
| `industries` | Sources and sinks: `industry_id`, `name`, `tile`, `accepts`, `produces` (a block per cargo: `last_month`, `transported`, `waiting`) |
| `towns` | `town_id`, `name`, `tile`, `population`, `houses`, `rating` |
| `competitors` | Rivals' **public** figures only |
| `available_engines` | What can be bought this year: `engine_id`, `name`, `kind`, `mode`, `cargo`, `capacity`, `cost`, `running_cost`, `max_speed`, `reliability` |
| `terrain_legend` | What each one-character terrain code means |
| `recent_events` | World events from recent turns |

Two things this observation does **not** carry, stated here because their absence
shapes what an agent can plan:

- **No price list.** OpenTTD quotes construction costs by attempting the build, so
  an agent budgets from engine `cost` and from what its accepted actions charged,
  not from a table.
- **No catchment or connectivity.** Stations do not report which industries and
  towns they cover, nor which other stations they reach. Coverage has to be
  inferred from distance, and whether two stations are connected has to be
  inferred from whether vehicles between them actually deliver.

### The map

A human player can see the landscape, so the agent gets the structured
equivalent — withholding it would test guessing rather than planning. What it
does not get is the whole grid every turn. On a default 256×256 map that is
67,074 bytes, two thirds of the observation, byte-identical from one turn to the
next.

`map.terrain` is instead a list of squares, one around each industry, town,
station and depot. Each has an `origin` of `[x0, y0]` and `rows`, so the class of
tile `[x, y]` inside it is `rows[y - y0][x - x0]` — the same indexing as the full
grid, over a smaller area. Squares already contained in another are dropped.

The radius is `map.station_coverage` (OpenTTD's own
`GSStation.GetCoverageRadius`, which the game's catchment settings decide) plus
one tile for the road or track reaching the station. Beyond that there is nothing
to show: a station only collects from inside its catchment, and `ConnectRoad`
hands the ground *between* two places to OpenTTD's pathfinder, which the agent
never has to inspect.

`map.terrain_changes` lists every tile that differs from the map as the episode
found it, as `[x, y, code]`. Measured against the opening map rather than the
previous turn, so something built in month two is still reported in month twenty,
and a resumed episode reports the same set as an unbroken one.

## Response envelope

```json
{
  "thoughts": "free text, recorded, never parsed for actions",
  "plan":   { "horizon_turns": 12, "goals": ["stable objective names"] },
  "notes":  "text carried into the next turn when memory is stateful",
  "actions": [ { "action": "BuildStation", "tile": [12, 30], "kind": "TRUCK" } ]
}
```

Only `actions` is required. The parser is tolerant about *packaging* (Markdown
fences, surrounding prose, a trailing comma) and strict about *content*: the
envelope must validate against the response schema. There is **no**
natural-language interpretation of actions — an unparseable response produces a
recorded parse failure and a formatting-repair retry, never a guessed action.

## Actions

21 action types across five categories, tabulated in full under
[Action reference](#action-reference) below. `python -m benchmark list actions`
prints the same list with complete schemas; `python -m benchmark export-schema DIR`
writes them as JSON Schema.

Two rules that trip up new agents:

- Actions execute **in order** within a turn, and the observation is re-read after
  each accepted mutating action, so an id created earlier in the turn *is* usable
  later in the same turn — build a station and rename it in one reply if you like.
  What you cannot do is refer to an id that no action has created yet.
- `SkipTurn` is the only non-mutating action. An empty action list is treated as a
  skip but records no reasoning.

## Validation

Every action passes two gates. A rejection at either is recorded *with an
explanation* and fed back to the agent on the next turn.

| Stage | Question | Example rejection |
|---|---|---|
| `schema` | Well-formed action of a known type? | `unknown action 'BuildTrain'; did you mean 'BuildRail'?` |
| `environment` | Does OpenTTD accept it? | `ERR_AREA_NOT_CLEAR` |

There was once a stage between them that re-checked an action against the
observation. It is gone: every such check is a second implementation of a rule
OpenTTD already owns, and it can disagree with the one that actually decides.
OpenTTD's own refusals are better feedback than a pre-check would synthesise.

## Memory

Two modes, and the choice is part of the agent configuration, not the model:

- **`stateless`** — only the current observation and last turn's feedback.
- **`stateful`** — additionally the agent's own notes, its declared plans, and a
  compressed summary of older turns, up to a token budget (16k / 64k / 256k / 1m).

The budget is enforced with a provider-independent token estimate, deliberately not
each vendor's tokeniser: otherwise "64k of memory" would mean a different amount of
history per provider and confound every cross-provider comparison.

## Thinking budget

Five levels — `none`, `short`, `medium`, `long`, `unlimited` — mapped by each
provider adapter onto its own mechanism (`output_config.effort`,
`reasoning_effort`, and so on). The *names* belong to the benchmark, so "medium
thinking" means the same configured intent across the leaderboard even though the
underlying knob differs.

A provider that cannot honour a requested parameter causes the run to **fail before
it starts**, rather than dropping the parameter silently. See
[reproducibility.md](reproducibility.md).

## Recorded artefacts

Per turn, all of it, with nothing summarised away:

```
turns/turn-0001/
  state.json           the observation the agent saw, byte-identical
  prompt.txt           the exact prompt sent
  response.txt         the raw model output
  parsed_actions.json  parse result + per-action validation results
  metrics.json         metric snapshot after the turn
  turn.json            timing, usage, cost, environment turn report
```

`turn.json` is written last, so its presence means the turn's record is complete.
Resume relies on that invariant.

Alongside them, per episode: `checkpoint.sav` (OpenTTD's own savegame) and
`checkpoint.json` (the turn position), written in that order and deleted when the
episode finishes.

## Action reference

<!-- BEGIN GENERATED: actions -->

Required fields are shown in bold. Every action is an exact JSON object; unknown fields are rejected rather than ignored.

### Admin

| Action | Fields | Mutating | Description |
|---|---|---|---|
| `RenameStation` | **`name`**, **`station_id`** | yes | Rename a station. Has no economic effect; recorded for naming-consistency analysis. |

### Control

| Action | Fields | Mutating | Description |
|---|---|---|---|
| `SkipTurn` | `reason` | no | Do nothing this turn. The only action that does not change the world; use it deliberately rather than emitting an empty action list. |

### Finance

| Action | Fields | Mutating | Description |
|---|---|---|---|
| `TakeLoan` | **`amount`** | yes | Draw down more of the available loan facility, up to the maximum. |
| `RepayLoan` | **`amount`** | yes | Repay part of the outstanding loan from cash, reducing interest. |

### Fleet

| Action | Fields | Mutating | Description |
|---|---|---|---|
| `PurchaseVehicle` | `cargo`, `count`, **`depot_tile`**, **`engine_id`**, `name`, `orders` | yes | Buy a vehicle from a depot and give it a route. The engine must be available in the current year and match the depot's mode. |
| `SellVehicle` | **`vehicle_id`** | yes | Sell a vehicle for its depreciated value. It must be stopped in a depot. |
| `ModifyOrders` | **`orders`**, **`vehicle_id`** | yes | Replace a vehicle's schedule wholesale. |
| `SendVehicleToDepot` | **`vehicle_id`** | yes | Order a vehicle to the nearest depot for servicing, which restores reliability. |
| `StartStopVehicle` | **`running`**, **`vehicle_id`** | yes | Start or stop a vehicle. Stopped vehicles earn nothing but still cost. |

### Infrastructure

| Action | Fields | Mutating | Description |
|---|---|---|---|
| `BuildRail` | `direction`, **`from`**, **`to`** | yes | Lay rail track along the straight line between two tiles. Both tiles must share a row, a column or a 45-degree diagonal, and both endpoints must be clear land -- a station or depot is entered from the track tile beside it, so lay track up to its neighbour rather than onto it. |
| `BuildRoad` | **`from`**, **`to`** | yes | Lay road along the straight line between two tiles. The two tiles must share an x or a y: diagonals are refused. Both endpoints must be clear land -- a station or depot is entered from the road tile beside it, so lay road up to its neighbour rather than onto it. |
| `ConnectRoad` | **`from`**, **`to`** | yes | Connect two tiles by road, letting OpenTTD's own pathfinder choose the route. It goes around obstacles and bridges or tunnels where it must, so unlike BuildRoad the tiles between need not be clear or in a straight line. Prefer this for joining two places; use BuildRoad only for a specific short segment. Reports how many tiles, bridges and tunnels it built and what they cost. |
| `BuildStation` | **`kind`**, `length`, `name`, `platforms`, **`tile`** | yes | Build a station. Its catchment area collects cargo from nearby towns and industries. |
| `BuildDepot` | **`kind`**, **`tile`** | yes | Build a depot, where vehicles of the matching mode are bought and serviced. |
| `BuildBridge` | **`from`**, **`mode`**, **`to`** | yes | Bridge the gap between two tiles, crossing water or lower ground. |
| `BuildTunnel` | **`from`**, **`mode`**, **`to`** | yes | Drive a tunnel between two tiles through higher ground. |
| `BuildAirport` | `name`, `size`, **`tile`** | yes | Build an airport. Shorthand for BuildStation with kind AIRPORT, plus a size class that sets capacity and cost. |
| `BuildDock` | `name`, **`tile`** | yes | Build a dock on a coastal tile. Shorthand for BuildStation with kind DOCK. |
| `BuildSignal` | **`tile`**, `type` | yes | Place a signal on an existing rail tile to allow more trains to share track. |
| `Terraform` | **`direction`**, **`from`**, **`to`** | yes | Raise, lower or level terrain over a rectangular area. |
| `Demolish` | **`from`**, **`to`** | yes | Clear owned infrastructure from a rectangular area. Refunds nothing. |

<!-- END GENERATED: actions -->
