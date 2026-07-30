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

1. **Repair** — a vehicle whose route is broken is worth more than a new one, so
   missing track between consecutive stops is built first.
2. **Exploit** — staff a connected station pair that no vehicle serves. Purchases are
   sized to the cargo actually waiting, not to a flat guess.
3. **Expand** — connect the best unserved producer/consumer pair, budgeting for the
   vehicles as well as the concrete.
4. **Finance** — borrow only when a concrete purchase is blocked; repay when cash is
   comfortable, so interest is not paid for nothing.

Route value is scored as `production_rate × distance ** 0.75`, which is the shape of
revenue when a route is production-limited (most are): payment per unit rises with
haul length while the volume available is fixed by the industry, so the longer haul
wins. It reads the terrain grid, so it does not propose builds on water, and the
object lists, so it does not propose builds on top of an industry.

## Deliberate limitations

It is a floor, not a strong opponent:

- Road and truck only. It never uses rail, ships, aircraft, bridges or tunnels.
- No network topology planning; every route is an independent L-shaped road.
- No reaction to competitors, closures, recessions or engine generations.
- No use of `TRANSFER` or multi-leg routing.

## Measured behaviour

**Not yet measured against real OpenTTD.** The numbers previously published here
(composite ≈ 0.41 over five seeds, route validity 1.0) were measured against the
reference simulator, which has been deleted. They are not reproducible and have
been removed rather than carried forward: a floor measured in a different economy
is not a floor.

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
