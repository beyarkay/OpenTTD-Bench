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
wins. It reads the ground the observation covers, so it does not propose builds
on water or on an occupied tile, and the object lists, so it does not propose
builds on top of an industry.

It used to also check that an L-shaped road between two sites stayed on land. The
observation no longer carries the ground *between* two places — `ConnectRoad`
hands that to OpenTTD's pathfinder, which bridges and tunnels as needed — so the
check went with it, and a route across water is refused by the game rather than
declined by the baseline.

## Deliberate limitations

It is a floor, not a strong opponent:

- Road and truck only. It never uses rail, ships or aircraft directly, though
  `ConnectRoad` will bridge and tunnel on its behalf where the ground demands it.
- No network topology planning; every route is independent.
- No reaction to competitors, closures, recessions or engine generations.
- No use of `TRANSFER` or multi-leg routing.

## Measured behaviour

**It plays, and no published figure describes the current benchmark.**

It has completed eight-turn episodes over three seeds against OpenTTD 14.1,
opening freight routes and hauling cargo on every one — 26 to 155 units a month,
with company values of £1, £13,513 and £1. Those numbers were measured on a
64×64 generated world, and the benchmark now plays OpenTTD's default 256×256 new
game, which is sixteen times the area with four times the industries. A floor
measured on a different map is not a floor for this one, so they are recorded
here as history rather than published as a baseline.

What the runs did establish, and what carries over:

- It reads the OpenTTD observation and opens real routes that move real cargo.
- Its weakness is thinness. It opened five routes in eight turns and left 769
  units of coal stacked at one station; it now reinforces a busy route before
  opening another, but it still spreads itself further than the traffic warrants.
- Its rejections are honest ones from the game — `ERR_AREA_NOT_CLEAR` on an
  occupied tile, `ERR_FLAT_LAND_REQUIRED` on a slope — not harness errors.

Reproduce with:

```bash
python -m benchmark run --provider heuristic --model heuristic-v1 \
  --thinking none --scenario default --seed 0 --seed 1 --seed 2
```

Budget about a minute of wall time per turn: OpenTTD runs in real time, and a turn
is thirty in-game days.
