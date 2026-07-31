# The heuristic baseline

`--provider heuristic --model heuristic-v1 --thinking none`

A deterministic rule-based player, published as a baseline. Two reasons it exists,
both structural:

1. **Scores without a baseline are close to meaningless.** A reader cannot tell
   whether a final company value of £2M reflects genuine strategy or is what any
   rule-follower achieves on that map.
2. **It proves the prompt is complete.** The baseline plays using *only the text of
   the prompt*, parsing the observation back out of it. If it can play, the prompt
   provably contains everything an agent needs, and there is no hidden channel.

## Strategy

Priority order, re-evaluated every turn:

1. **Repair** — a vehicle that is running but has not moved and has earned
   nothing has a route that does not work, so that gets rebuilt before anything
   new is bought.
2. **Exploit** — staff a station pair nothing serves. A pair is recognised by
   what is in range of each end: a producer beside one and a consumer of the same
   cargo beside the other, since that is the only reason it builds a pair.
3. **Expand** — connect the best unserved producer/consumer pair, budgeting for the
   vehicles as well as the concrete.
4. **Finance** — borrow only when a concrete purchase is blocked; repay when cash is
   comfortable, so interest is not paid for nothing.

The first vehicle on a route is bought before any cargo is waiting, deliberately.
An industry sends nothing to a station until a vehicle has called there to load,
so holding out for waiting cargo first is a deadlock. After that, fleet size
follows the backlog that appears.

Route value is scored as `production_rate × distance ** 0.75`, which is the shape of
revenue when a route is production-limited (most are): payment per unit rises with
haul length while the volume available is fixed by the industry, so the longer haul
wins. It reads the terrain grid, so it does not propose builds on water, and the
object lists, so it does not propose builds on top of an industry.

## Deliberate limitations

It is a floor, not a strong opponent:

- Road and truck only. It never uses rail, ships or aircraft directly, though
  `ConnectRoad` will bridge and tunnel on its behalf where the ground demands it.
- No network topology planning; every route is independent.
- No reaction to competitors, closures, recessions or engine generations.
- No use of `TRANSFER` or multi-leg routing.

## Measured behaviour

**Not yet measured against real OpenTTD.** The numbers previously published here
were measured against the reference simulator, which has been deleted. They are
not reproducible and have been removed rather than carried forward: a floor
measured in a different economy is not a floor.

What is known about it against OpenTTD 14.1, from short runs during the migration:

- It reads the OpenTTD observation and proposes real routes. Two simulator-era
  assumptions had to be fixed first — it filtered industries on an `open` flag
  OpenTTD does not send, so it saw no candidates at all and skipped every turn,
  and it read production as a bare number where OpenTTD sends a block.
- OpenTTD rejects some of its builds with `ERR_AREA_NOT_CLEAR`, which is the game
  telling it that a chosen tile has something on it. Avoiding industry and town
  tiles fixed the common case; whether its L-shaped roads survive real terrain
  over a full episode has not been established.

Until it has played complete episodes over several seeds against OpenTTD, treat it
as a harness test rather than as a published floor. Reproduce with:

```bash
python -m benchmark run --provider heuristic --model heuristic-v1 \
  --thinking none --scenario startup_classic --seed 0 --seed 1 --seed 2
```

Budget about a minute of wall time per turn: OpenTTD runs in real time, and a turn
is thirty in-game days.
