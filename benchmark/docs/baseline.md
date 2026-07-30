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
wins. It reads the terrain grid, so it does not propose builds on water.

## Deliberate limitations

It is a floor, not a strong opponent:

- Road and truck only. It never uses rail, ships, aircraft, bridges or tunnels.
- No network topology planning; every route is an independent L-shaped road.
- No reaction to competitors, closures, recessions or engine generations.
- No use of `TRANSFER` or multi-leg routing.

## Measured behaviour

On `startup_classic`, 48 turns, five seeds (`SIM_VERSION` 1.0.0):

- Composite ≈ 0.41, CV ≈ 0.35 across seeds
- Invalid action rate ≈ 0.02–0.08, **repeated-rejection rate 0.00** — it does not
  re-propose a rejected action
- Route validity 1.0 — every vehicle it buys has a traversable route
- Final company value ranges from about −£127k to +£23k depending on the map

That spread is the useful part: it is profitable on favourable maps and loss-making
on unfavourable ones, which means the scenario set discriminates and leaves clear
headroom above the floor. One seed produces no route at all, because its narrow
filter (trucks only, straight-segment land paths, 6–34 tile hauls) finds no candidate
— an agent with the full action set has options the baseline does not.

Reproduce with:

```bash
python -m benchmark run --provider heuristic --model heuristic-v1 \
  --thinking none --scenario startup_classic --seed 0 --seed 1 --seed 2
```
