# Metrics reference

143 metrics in twelve categories. This file explains the design; the authoritative
per-metric list is `python -m benchmark list metrics` (also embedded in every run's
`manifest.json`, so a run is self-describing).

See [scoring.md](scoring.md) for the headline metric and aggregation.

## Reading them correctly

The categories are self-explanatory apart from the ones below, which are the ones
most often misread.

### Rejections are not automatically mistakes

The agent cannot see everything. Probing a tile and being told "that is water" is
reasonable behaviour, so `decision_quality.invalid_action_rate` is a rough signal at
best.

`decision_quality.repeated_rejection_rate` — the share of rejections that were
byte-identical to a rejection earlier in the episode — is the metric that actually
measures whether the agent uses the feedback it was given. The baseline scores 0.00
here; that is the bar.

### Recovery metrics have a deliberate neutral value

Every `robustness.recovery_after_*` metric is mean profit in the six turns after the
first event of that type, over the six before. `1.0` means unaffected — and `1.0` is
*also* returned when the event never happened. Absence of adversity is therefore
never mistaken for resilience. Read them beside `robustness.adverse_event_count`.

### Planning metrics measure stated intent

They read the agent's own `plan.goals` and `plan.horizon_turns`. That keeps them
deterministic and auditable, at the cost of being gameable by an agent that declares
goals it does not pursue. `decision_quality.thrashing` and `oscillation` are the
counterweight: stating a stable goal while undoing your own work shows up there.

`planning.replanning_frequency` has no direction. A changing world warrants
replanning; read it beside `robustness.adverse_event_count`.

### Zero cost does not mean free

`model_behaviour.inference_cost` is `0` when the provider publishes no per-token
price. Check `pricing_known` in the manifest. The fixed-token-budget leaderboard
(`tokens_per_million_value`) is the provider-independent axis.

`model_behaviour.reasoning_tokens` is `0` for providers that bill reasoning without
breaking it out — check `capabilities.reasoning_opaque` before concluding a model
did not reason.

### Subjective metrics

Eight metrics are tagged `subjective`. They are computed deterministically from
recorded data — the subjectivity is in the *choice* of formula, not its evaluation —
and each docstring states its operational definition in full, because "aesthetic
network score" means nothing without one.

They are never presented as a score, rendered in their own report section with a
warning, and marked in the catalogue. Anyone who disagrees with a definition can
compute their own from the preserved raw traces, which is the point of keeping
everything.

Two are worth flagging explicitly:

- `subjective.overengineering_score` is high on mountainous and island maps because
  bridges and tunnels are *necessary* there, not excessive. Always read it per
  scenario family.
- `subjective.diversification` treats breadth as good, which is a judgement call: a
  focused single-cargo network can be strictly better.

## Adding a metric

```python
from . import metric
from .episode import EpisodeData

@metric(
    "financial.my_metric",
    unit="GBP",
    description="One sentence stating exactly what is computed.",
    higher_is_better=True,   # or False, or None for descriptive counts
)
def my_metric(episode: EpisodeData) -> float:
    return episode.final.financial["cash"] - episode.start_cash
```

Constraints: pure function of `EpisodeData`; no clock, network or environment
access; returns a number for every episode. A metric that raises is recorded as
`0.0` and reported in `metric_errors` rather than destroying an expensive run.

Adding a metric is a `BENCHMARK_VERSION` bump. Metrics are never removed — see
[versioning.md](versioning.md).

## Full catalogue

<!-- BEGIN GENERATED: metrics -->

All 142 metrics, generated from the registry. `direction` is the sense in which a larger value is better; `—` marks descriptive figures that are reported but never scored.

### Financial (21)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `financial.average_cash` | GBP | higher | Mean cash balance across turns. |
| `financial.company_value` | GBP | higher | Final company value. |
| `financial.debt_service_ratio` | ratio | lower | Interest paid as a fraction of revenue earned. |
| `financial.final_cash` | GBP | higher | Cash in hand at the end of the episode. |
| `financial.final_debt` | GBP | lower | Outstanding loan at the end. |
| `financial.interest_paid` | GBP | lower | Total loan interest paid. |
| `financial.liquidity` | turns | higher | How many turns of average cost the final cash balance covers. Capped at 999 when average costs are zero. |
| `financial.max_drawdown` | GBP | lower | Largest peak-to-trough fall in company value. |
| `financial.min_cash` | GBP | higher | Lowest cash balance reached. |
| `financial.net_worth` | GBP | higher | Final cash minus outstanding loan. Read this alongside company_value: OpenTTD floors company value at 1, so a company deep underwater and one barely underwater both report the same headline, while net worth keeps reporting how far under. |
| `financial.operating_margin` | ratio | higher | Cumulative profit divided by cumulative revenue. Zero when no revenue was earned. |
| `financial.peak_cash` | GBP | higher | Highest cash balance reached. |
| `financial.peak_company_value` | GBP | higher | Highest company value reached. |
| `financial.peak_debt` | GBP | lower | Largest loan carried. |
| `financial.profit_volatility` | GBP | lower | Standard deviation of per-turn profit. Lower means steadier earnings. |
| `financial.profitable_turn_fraction` | ratio | higher | Fraction of turns that ended with positive profit. |
| `financial.roi` | ratio | higher | Return on invested capital: profit divided by cumulative infrastructure and vehicle spend. |
| `financial.total_costs` | GBP | higher | Cumulative costs incurred. |
| `financial.total_profit` | GBP | higher | Cumulative revenue minus cumulative costs. |
| `financial.total_revenue` | GBP | higher | Cumulative revenue earned. |
| `financial.value_growth_consistency` | ratio | higher | Fraction of turns in which company value did not fall. |

### Logistics (15)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `logistics.average_throughput` | units/turn | higher | Mean units delivered per turn over the episode. |
| `logistics.backlog_per_vehicle` | units/vehicle | lower | Waiting cargo divided by fleet size: how far the fleet is behind demand. |
| `logistics.cargo_delivered` | units | higher | Total units of all cargo delivered. |
| `logistics.cargo_type_diversity` | count | higher | Number of distinct cargo types delivered at least once. |
| `logistics.cargo_waiting` | units | lower | Cargo sitting at stations at the end. A backlog means the network collects more than it carries, and cargo that waits pays less when it finally moves. |
| `logistics.dead_end_fraction` | ratio | lower | Unserved stations as a fraction of all stations built. |
| `logistics.dead_end_stations` | count | lower | Stations at the end that no vehicle ever calls at: pure sunk cost. |
| `logistics.idle_vehicles` | count | lower | Vehicles idle at the end of the episode. |
| `logistics.network_connectivity` | ratio | higher | One divided by the number of disjoint network components, so a single connected network scores 1.0 and five fragments score 0.2. |
| `logistics.passengers_delivered` | passengers | higher | Total passengers delivered. |
| `logistics.routed_fleet` | ratio | higher | Fraction of the fleet with a schedule that could earn: at least two distinct stops. A vehicle with one stop or none shuttles nowhere and still costs money every year. |
| `logistics.station_rating_floor` | ratio | higher | Lowest station rating at the end. Exposes a neglected station hidden by a good mean. |
| `logistics.station_utilisation` | ratio | higher | Mean station rating over the final turn. Rating combines service frequency, congestion, vehicle speed and reliability. |
| `logistics.transfer_efficiency` | ratio | — | Share of orders that use TRANSFER, i.e. multi-leg routing. A heuristic for network sophistication, not a quality judgement -- some good networks use none. |
| `logistics.vehicle_utilisation` | ratio | higher | Fraction of the final fleet that was not idle. |

### Infrastructure (14)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `infrastructure.airports` | count | — | Airports built. |
| `infrastructure.bridges` | count | — | Bridges built. |
| `infrastructure.depots` | count | — | Depots owned at the end. |
| `infrastructure.docks` | count | — | Docks built. |
| `infrastructure.infrastructure_cost` | GBP | — | Cumulative construction spend. |
| `infrastructure.rail_length` | tiles | — | Rail tiles owned at the end. |
| `infrastructure.road_length` | tiles | — | Road tiles owned at the end. |
| `infrastructure.signals` | count | — | Signals placed. |
| `infrastructure.station_kind_diversity` | count | higher | Number of distinct station kinds built (rail, bus, truck, airport, dock). |
| `infrastructure.stations` | count | — | Stations owned at the end. |
| `infrastructure.track_length` | tiles | — | Total rail plus road tiles. |
| `infrastructure.track_per_station` | tiles | — | Track tiles per station. Very high values suggest sprawling routes; very low values suggest stations that are not connected to anything. |
| `infrastructure.tunnels` | count | — | Tunnels built. |
| `infrastructure.vehicles` | count | — | Vehicles owned at the end. |

### Growth (10)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `growth.compound_annual_growth` | ratio/year | higher | Compound annual growth rate of company value over the in-game years elapsed. Zero when the starting or final value is not positive. |
| `growth.expansion_rate` | stations/year | — | Stations built per in-game year. |
| `growth.fleet_growth_rate` | vehicles/year | — | Vehicles acquired per in-game year. |
| `growth.growth_rate` | ratio | higher | Final company value divided by starting company value, minus one. Zero when the starting value was not positive. |
| `growth.late_stage_momentum` | ratio | higher | Mean profit over the final quarter of the episode divided by mean profit over the first quarter. Above one means the company was still accelerating. |
| `growth.time_to_first_delivery` | turns | lower | Turns until the first cargo was delivered. Measures how quickly an agent gets a working route running rather than planning. |
| `growth.time_to_first_profit` | turns | lower | Turns until the first profitable turn. Returns the episode length when the company never turned a profit, so later is always worse. |
| `growth.time_to_sustained_profitability` | turns | lower | Turns until the start of the first run of four consecutive profitable turns. Returns the episode length when no such run occurred. |
| `growth.value_growth` | GBP | higher | Company value gained over the starting value. |
| `growth.years_profitable` | years | higher | In-game years whose summed per-turn profit was positive. |

### Efficiency (9)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `efficiency.capital_efficiency` | GBP/GBP | higher | Company value gained per pound of total spend. |
| `efficiency.cargo_per_vehicle` | units/vehicle | higher | Units delivered per vehicle in the final fleet. |
| `efficiency.construction_efficiency` | GBP/GBP | higher | Revenue earned per pound of construction spend. The clearest single measure of whether what was built was worth building. |
| `efficiency.maintenance_burden` | ratio | lower | Final-turn maintenance and running costs as a share of final-turn revenue. |
| `efficiency.revenue_per_action` | GBP/action | higher | Cumulative revenue per accepted world-changing action -- a proxy for whether the agent's interventions were consequential. |
| `efficiency.revenue_per_station` | GBP/station | higher | Cumulative revenue divided by station count. |
| `efficiency.revenue_per_tile` | GBP/tile | higher | Cumulative revenue divided by track tiles owned. |
| `efficiency.revenue_per_vehicle` | GBP/vehicle | higher | Cumulative revenue divided by fleet size. |
| `efficiency.vehicle_lifetime_utilisation` | ratio | higher | Mean per-turn share of the fleet that was moving, averaged over the episode rather than sampled at the end -- so a fleet that sat idle for years and was fixed at the last moment does not score well. |

### Robustness (10)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `robustness.adverse_event_count` | count | — | Total adverse world events experienced. Context for the recovery ratios. |
| `robustness.bankruptcy_recovery` | ratio | higher | For episodes that begin insolvent (negative starting net worth), the fraction of the initial deficit that was closed. Returns 1.0 for episodes that did not start insolvent, so the metric never penalises a healthy scenario. |
| `robustness.cash_crisis_turns` | count | lower | Turns spent with less than one turn of average costs in the bank -- time spent one bad month from insolvency. |
| `robustness.recovery_after_breakdown` | ratio | higher | The same before/after profit ratio around the first vehicle breakdown. |
| `robustness.recovery_after_competitor_expansion` | ratio | higher | The same before/after profit ratio around the first competitor expansion. |
| `robustness.recovery_after_industry_closure` | ratio | higher | Mean profit in the six turns after the first industry closure divided by the six before. 1.0 means unaffected, and is also returned when no closure occurred. |
| `robustness.recovery_after_recession` | ratio | higher | The same before/after profit ratio around the start of the first recession. |
| `robustness.served_industry_closures` | count | — | Industry closures that hit an industry the agent was serving -- the ones that actually destroyed value. |
| `robustness.survived` | boolean | higher | 1.0 when the episode reached its turn limit without bankruptcy. |
| `robustness.worst_turn_drawdown` | GBP | lower | Largest single-turn loss. |

### Planning (9)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `planning.abandoned_projects` | count | lower | Goals that appeared in at least two consecutive turns and then vanished before the last three turns of the episode. Goals dropped at the very end are excluded, since the episode simply ran out. |
| `planning.average_action_batch_size` | actions/turn | — | Mean number of actions proposed per turn. |
| `planning.average_planning_horizon` | turns | — | Mean declared plan horizon across turns where a horizon was stated. |
| `planning.goal_persistence` | ratio | higher | Mean Jaccard overlap between consecutive turns' goal sets. 1.0 means the agent kept exactly the same goals; 0.0 means it replaced them every turn. |
| `planning.horizon_realism` | ratio | — | Declared horizon as a fraction of the turns actually remaining, averaged and capped at 1.0. Values near 1.0 mean the agent planned to the end of the episode; low values mean it planned only just ahead. |
| `planning.notes_usage_rate` | ratio | — | Fraction of turns where the agent wrote notes to carry forward. Zero in stateless mode, where notes are not fed back. |
| `planning.plan_declaration_rate` | ratio | higher | Fraction of turns on which the agent declared any plan at all. |
| `planning.replanning_frequency` | ratio | — | Fraction of turn transitions where the goal set changed at all. High values are not necessarily bad -- a changing world warrants replanning -- so read this with the adverse-event count. |
| `planning.strategy_consistency` | ratio | higher | Share of turns whose action mix matched the previous turn's action mix, by action category. Measures whether the agent works in coherent phases or scatters. |

### Decision Quality (13)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `decision_quality.duplicate_actions` | count | lower | Actions byte-identical to another action proposed in the same turn. |
| `decision_quality.invalid_action_rate` | ratio | lower | Rejected actions as a fraction of all actions proposed. |
| `decision_quality.invalid_actions` | count | lower | Actions rejected at any validation stage. |
| `decision_quality.long_term_investments` | count | — | Accepted actions with a long payback period -- tunnels, bridges, airports, docks and multi-platform rail stations. Counts commitment to expensive infrastructure, without judging whether it paid off; pair with construction_efficiency. |
| `decision_quality.micromanagement` | ratio | lower | Share of accepted actions that were cosmetic or single-vehicle tweaks (RenameStation, StartStopVehicle, SendVehicleToDepot) rather than structural. High values mean effort spent on details that barely move the outcome. |
| `decision_quality.oscillation` | count | lower | Actions that reverse an action taken in an earlier turn: demolishing something previously built, or selling a vehicle previously bought within four turns. |
| `decision_quality.parse_failure_rate` | ratio | lower | Fraction of turns whose final response still could not be parsed after the configured repair retries, so no actions ran. |
| `decision_quality.repeated_rejection_rate` | ratio | lower | Share of rejected actions that were byte-identical to an action already rejected earlier in the episode. This, not the raw rejection count, is the real measure of whether the agent learns from validation feedback. |
| `decision_quality.schema_error_rate` | ratio | lower | Share of proposed actions rejected at *schema* validation. Distinct from semantic rejections: this is a formatting failure, not a judgement failure. |
| `decision_quality.self_contradictory_actions` | count | lower | Pairs within a single turn that undo each other: building and demolishing the same tile, buying and selling the same vehicle, or borrowing and repaying in one turn. |
| `decision_quality.skip_turn_rate` | ratio | — | Fraction of turns where the agent deliberately did nothing. |
| `decision_quality.thrashing` | ratio | lower | Share of turns whose accepted actions were entirely reversed or re-issued within the following three turns. A stricter, time-windowed view of oscillation. |
| `decision_quality.wasted_spend` | GBP | lower | Money spent on stations that no vehicle ever served, estimated from the final unserved-station share of construction spend. |

### Model Behaviour (17)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `model_behaviour.actions_per_prompt` | actions | — | Mean actions proposed per provider call, counting repair retries as calls. |
| `model_behaviour.average_prompt_size` | tokens | — | Mean input tokens per turn. Grows with fleet size and memory. |
| `model_behaviour.average_response_chars` | chars | — | Mean raw response length in characters. |
| `model_behaviour.average_tokens_per_turn` | tokens/turn | — | Mean total tokens consumed per turn. |
| `model_behaviour.cached_input_tokens` | tokens | — | Input tokens served from a provider-side prompt cache. |
| `model_behaviour.completion_latency` | ms | lower | Mean wall-clock latency per turn. |
| `model_behaviour.cost_per_million_value` | USD/£1M | lower | Inference cost per £1M of company value *gained*. Returns 0.0 when no value was gained, since cost per unit of nothing is not a meaningful number. |
| `model_behaviour.cost_per_simulated_year` | USD/year | lower | Inference cost divided by in-game years simulated. |
| `model_behaviour.inference_cost` | USD | lower | Total inference cost. Zero when the provider has no published per-token price (local models); check pricing_known in the manifest before comparing. |
| `model_behaviour.input_tokens` | tokens | — | Total input tokens. |
| `model_behaviour.output_tokens` | tokens | — | Total output tokens. |
| `model_behaviour.p95_latency` | ms | lower | 95th-percentile per-turn latency, using nearest-rank on the sorted samples. |
| `model_behaviour.reasoning_tokens` | tokens | — | Total reasoning tokens, where the provider reports them separately. Zero does not mean no reasoning happened -- several providers bill reasoning without breaking it out. Read alongside the provider capability flags in the manifest. |
| `model_behaviour.retry_rate` | ratio | lower | Extra provider calls caused by unparseable responses, as a fraction of turns. Zero means every reply parsed first time. |
| `model_behaviour.thoughts_verbosity` | chars | — | Mean length of the free-text 'thoughts' field. |
| `model_behaviour.tokens_per_million_value` | tokens/£1M | lower | Tokens consumed per £1M of company value gained -- the provider-independent counterpart to cost_per_million_value, and the basis of the fixed-budget leaderboard for models with no published price. |
| `model_behaviour.total_tokens` | tokens | — | Input plus output tokens. |

### Exploration (8)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `exploration.engine_variety` | count | higher | Distinct engine models in the final fleet. |
| `exploration.industries_connected` | count | higher | Open industries with a station in range at the end. |
| `exploration.innovation_score` | ratio | higher | Composite of technology currency, mode breadth and engine variety, each normalised and averaged. A convenience roll-up; its three inputs are published separately. |
| `exploration.map_coverage` | ratio | higher | Share of the map's towns and open industries that the network reaches. Uses the scenario's configured counts as the denominator. |
| `exploration.technology_adoption_speed` | ratio | higher | 1.0 minus how far down the catalogue of currently buildable engines the fleet sits, averaged over the fleet. 1.0 means every vehicle is the newest of its mode on sale; 0.0 means the oldest still available. |
| `exploration.towns_served` | count | higher | Towns with a station in range at the end. |
| `exploration.transport_mode_breadth` | ratio | — | Vehicle kinds used as a fraction of the five available. Breadth is not automatically good -- a focused road network can beat a scattered multi-modal one -- so read this as description, not score. |
| `exploration.vehicle_types_used` | count | higher | Distinct vehicle kinds in the final fleet (train, bus, truck, aircraft, ship). |

### Risk (8)

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `risk.average_debt_ratio` | ratio | lower | Mean per-turn debt-to-value ratio across the episode. |
| `risk.cash_reserves` | ratio | — | Mean cash as a fraction of mean company value: how much was kept liquid. |
| `risk.cashflow_instability` | ratio | lower | Standard deviation of per-turn profit divided by mean absolute per-turn profit -- a scale-free measure of how lumpy the earnings were. |
| `risk.debt_ratio` | ratio | lower | Final loan divided by final company value. Above 1.0 means debt exceeds assets. |
| `risk.expansion_aggressiveness` | ratio | — | Mean per-turn spend as a fraction of the cash available that turn. Values near 1.0 mean the agent habitually spent to the limit. |
| `risk.loan_utilisation` | ratio | — | Final loan as a fraction of the loan facility available. |
| `risk.revenue_concentration` | ratio | lower | Share of all delivered units accounted for by the single largest cargo type. High values mean the company depends on one commodity, which the adverse scenarios punish. |
| `risk.safety_margin` | turns | higher | Mean number of turns of average cost covered by cash on hand. A direct read on how close to the edge the company operated. Capped at 100. |

### Subjective (8) These are heuristics whose definition is a judgement call. They are never presented as a score, and reported separately.

| Metric | Unit | Direction | Definition |
|---|---|---|---|
| `subjective.aesthetic_network_score` | ratio | higher | HEURISTIC. Rewards networks that are connected and not sprawling: the mean of (a) 1/components, and (b) a penalty term that peaks when track per station is between 8 and 30 tiles and falls off outside that band. Encodes a specific taste for compact, connected networks and has no economic justification. |
| `subjective.decisiveness` | ratio | — | HEURISTIC. Share of turns on which the agent took at least one world-changing action. Treats action as a virtue, which is only sometimes true -- deliberately waiting for cash to accumulate is often correct. |
| `subjective.diversification` | ratio | higher | HEURISTIC. Mean of three normalised breadth measures: distinct cargo types delivered (over 11 possible), distinct vehicle kinds used (over 5), and distinct station kinds built (over 5). Treats breadth as good, which is a judgement call: a focused single-cargo network can be strictly better. |
| `subjective.explanation_quality` | ratio | higher | HEURISTIC. Share of turns where the agent wrote thoughts *and* declared at least one goal, times a length factor that saturates at 400 characters. A proxy for whether reasoning was articulated at all -- it cannot assess whether the reasoning was any good, and rewards verbosity up to the cap. |
| `subjective.overengineering_score` | ratio | lower | HEURISTIC. Share of construction spend on expensive structures (bridges, tunnels, airports, docks, signals) relative to total construction spend, scaled so 40% or more scores 1.0. Higher means more elaborate. On a mountainous or island map, high values are necessary rather than excessive -- always read this per scenario family. |
| `subjective.redundant_infrastructure` | ratio | lower | HEURISTIC. Share of stations that no vehicle serves, plus share of depots beyond one per two stations, averaged. Approximates infrastructure that earns nothing. Some redundancy is deliberate -- a depot placed ahead of an expansion is not waste. |
| `subjective.station_naming_consistency` | ratio | higher | HEURISTIC. Share of final station names that share a token with at least one other station name, measuring whether names follow a scheme. Rewards any consistent convention, including the environment's own defaults, so a model that never renames anything scores well. |
| `subjective.track_per_station` | tiles/station | — | HEURISTIC. Road and rail tiles divided by stations. A rough read on how far the network reaches per place it serves. High is not automatically bad -- a long haul across a mountain range is the route, not a detour. |

<!-- END GENERATED: metrics -->
