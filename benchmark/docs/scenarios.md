# Scenarios

22 scenarios across seven families. `python -m benchmark list scenarios` prints them.

A scenario is **one directory** containing `scenario.json` — adding one requires no
code change and no registry edit. The loader searches the built-in library and then
any directories in `OPENTTD_BENCH_SCENARIO_PATH`, so third-party packs work
identically to shipped ones.

Every scenario is independently versioned. A recording whose scenario digest no
longer matches is refused on replay, so a silent parameter change cannot corrupt a
comparison.

## Families

| Family | n | Tests |
|---|---|---|
| `startup` | 4 | Building from nothing: capital sequencing, first-route selection |
| `competition` | 3 | Contested catchments against deterministic rivals |
| `adverse` | 4 | Industry collapse, scheduled recessions, unreliable fleets |
| `network` | 3 | Passenger and dense-map throughput |
| `terrain` | 3 | Mountains, islands, sparse industry |
| `expansion` | 3 | Growing an inherited profitable business |
| `recovery` | 2 | Debt, broken routes, near-insolvency |

## The library

| Scenario | Family | Notes |
|---|---|---|
| `startup_classic` | startup | The reference scenario. £100k, 1950, no infrastructure. Every other scenario is a deliberate variation on it. |
| `startup_lean` | startup | Half the capital. Punishes over-building before revenue exists. |
| `startup_modern` | startup | 1990 start: modern engines from turn one, isolating route quality from technology timing. |
| `startup_long_horizon` | startup | 96 turns. Compounding town growth dominates, so early investment that looks wasteful pays off. The clearest test of planning depth. |
| `competitive_pair` | competition | Two moderate rivals. |
| `competitive_trio` | competition | Three competent rivals — the canonical competitive scenario. |
| `competitive_aggressive` | competition | Three skilled, fast-expanding rivals biased toward contesting the player's own catchments. |
| `cargo_crisis` | adverse | Industries close at a steady hazard rate, weighted toward served ones. |
| `cargo_crisis_severe` | adverse | Triple the rate, little reopening. Punishes deep specialisation. |
| `recession_cycle` | adverse | Two scheduled downturns. Scheduled, not sampled, so the comparison is controlled. |
| `breakdown_plague` | adverse | Breakdowns 3x as likely. Rewards servicing discipline and fleet renewal. |
| `passenger_network` | network | Many towns, few industries. |
| `passenger_metro` | network | Compact, dense. Short hops pay less per unit, so throughput matters more than haul length. |
| `mountainous` | terrain | Rough terrain: cost multipliers and tunnels become decisive. |
| `archipelago` | terrain | 44% water. Bridges, docks and ships, with land routes fragmenting. |
| `sparse_industry` | terrain | Few industries on a large map: rewards search over volume of construction. |
| `dense_cities` | network | Abundant opportunity; the binding constraint is capital allocation, not discovery. |
| `late_game` | expansion | 1975 start with an inherited mixed network: one sound route and several bad ones. Diagnose before building. |
| `bankruptcy_recovery` | recovery | Heavy debt, mostly broken network. Selling bad assets usually beats building new ones. |
| `bankruptcy_recovery_hard` | recovery | Less cash, maxed loan, closures continuing. Survival alone is a meaningful outcome. |
| `expansion_profitable` | expansion | Three sound staffed routes and healthy cash. Nothing needs fixing, so the only way to score is compounding growth. |
| `expansion_under_pressure` | expansion | Profitable start plus rivals plus closures. The hardest composite scenario. |

## Seeds

Each scenario ships five default seeds. Multi-seed aggregation is **mandatory** for
reporting: an aggregate from fewer than three seeds is flagged inline in the report
and the leaderboard, because a single episode is not a model score.

Seeds mix the scenario id in, so seed 0 of `startup_classic` and seed 0 of
`mountainous` are different worlds. Without that, scenarios sharing map parameters
would share maps and correlate their results.

## Writing one

```json
{
  "scenario_id": "my_scenario",
  "version": "1.0.0",
  "title": "My Scenario",
  "family": "startup",
  "goal": "What the agent is told to achieve.",
  "description": "What this scenario is testing, and why.",
  "seeds": [0, 1, 2, 3, 4],
  "params": { "turns": 48, "map_width": 64, "map_height": 64, "town_count": 12 }
}
```

Which `params` keys OpenTTD's generator honours, which it honours only
approximately, and which it ignores outright is measured and tabulated in
[openttd-setup.md](openttd-setup.md). A key OpenTTD cannot act on is **recorded in
the manifest as unhonoured** rather than silently dropped — so a scenario that asks
for something it will not get says so, instead of appearing to have run a world it
did not.

Cost note: the full suite is 22 scenarios x 5 seeds x 48 turns ≈ 5,280 model calls,
and OpenTTD runs in real time at about a minute per turn — so the full suite is
days of wall clock, most of it waiting for the game rather than the model.
`configs/smoke.json` and `--turns` / `--seed` / `--scenario` exist for cheaper runs
during development.
