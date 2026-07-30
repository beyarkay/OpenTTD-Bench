# Scoring methodology

## Principles

1. **The headline is OpenTTD's own number.** A run is judged on
   `financial.company_value` — what the game says the company is worth at the end
   of the episode. Nothing about it is this benchmark's opinion.
2. **Objective metrics are the explanation.** 143 metrics across twelve categories
   are computed and published independently. Any specific claim about a model
   should cite the metric that supports it.
3. **Subjective metrics are quarantined.** Eight heuristics are computed and
   published, in their own section, with their operational definitions attached,
   and are never presented as a score.
4. **Never a single run.** Every aggregate carries n, median, best, worst, a 95%
   confidence interval and a coefficient of variation. Fewer than three seeds
   triggers an inline warning in the report and the leaderboard.

## The metric registry

Adding a metric is one function:

```python
@metric("financial.final_cash", unit="GBP", description="Cash at the end.")
def final_cash(episode: EpisodeData) -> float:
    return episode.final.financial["cash"]
```

Rules every metric obeys:

- **Deterministic.** A pure function of recorded episode data. It may not read the
  clock, the network, or the environment. This is what lets anyone recompute the
  whole leaderboard from the preserved traces.
- **Total.** Returns a number for every episode. A metric that cannot be computed
  returns its documented neutral value, so aggregation never reasons about holes.
- **Directional or explicitly not.** `higher_is_better` is `True`, `False`, or
  `None` for descriptive counts. Only directional metrics are scored.

`python -m benchmark list metrics` prints the catalogue; it is also embedded in
every run's `manifest.json`.

### Categories

| Category | Count | What it captures |
|---|---|---|
| financial | 21 | Cash, value, margin, debt, ROI, volatility, liquidity |
| logistics | 16 | Cargo moved, utilisation, congestion, connectivity, dead ends |
| infrastructure | 14 | What was built, and its cost |
| growth | 10 | Growth rate, CAGR, time-to-profit, late-stage momentum |
| efficiency | 9 | Revenue per tile / vehicle / station; construction efficiency |
| robustness | 10 | Recovery after closures, competitors, breakdowns, recessions |
| planning | 9 | Declared horizon, goal persistence, replanning, abandonment |
| decision_quality | 13 | Invalid actions, repeated rejections, oscillation, thrashing |
| model_behaviour | 17 | Tokens, latency, cost, retries, cost per £1M of value |
| exploration | 8 | Towns and industries reached, technology adoption |
| risk | 8 | Debt ratio, reserves, aggressiveness, concentration |
| subjective | 8 | Documented heuristics, never presented as a score |

### Metrics worth reading carefully

Some metrics are easy to misread, so their definitions are deliberately narrow:

- **`decision_quality.invalid_action_rate`** is *not* a mistake count. The agent
  cannot see everything, so probing a tile and being told "that is water" is
  reasonable. **`repeated_rejection_rate`** — the share of rejections that were
  byte-identical to an earlier rejection — is the real measure of whether the agent
  uses the feedback it was given.
- **Recovery metrics** all share one shape: mean profit in the six turns after the
  first event of a type, over the six before. `1.0` means unaffected, and is *also*
  what is returned when the event never occurred — so absence of adversity is never
  mistaken for resilience.
- **`planning.*`** metrics read the agent's *declared* plan. They measure stated
  intent and follow-through, which keeps them deterministic and auditable at the
  cost of being gameable by an agent that states goals it does not pursue. The
  decision-quality metrics are the counterweight.
- **`model_behaviour.inference_cost`** is `0` when the provider has no published
  per-token price (local models). Check `pricing_known` in the manifest before
  comparing costs; the fixed-token-budget leaderboard exists for this case.

## Why there is no composite score

There was one: a weighted sum of fifteen normalised metrics in six groups, with
fixed anchors and a version string. It has been removed, and its removal is the
point rather than a simplification.

Every weight in it was a claim about what matters — that logistics is worth 0.20
and robustness 0.10 — and every anchor was a claim about what good looks like,
that £2M of value growth "scores 1.0". The benchmark had no standing to make
either claim. Worse, both were tuned against a reference simulator whose economy
has since been deleted, so against real OpenTTD they were calibrated to nothing
at all. Recalibrating would have meant inventing a fresh opinion about a game
that already keeps score.

**Company value is that score.** It needs no anchors, no weights and no version
string. It is not a perfect measure of skill — a company can look good on a
generous map, which is exactly why multi-seed aggregation is mandatory — but it
is not arbitrary, and nobody has to be talked into what it means.

### The one thing to know about it

**OpenTTD floors company value at £1.** Any company worth zero or less reports
exactly £1, so the headline stops discriminating the moment a company goes
underwater. This is not hypothetical: in a three-seed run, one episode reported
£1 at turn 7 and still £1 at turn 8 while its net worth fell a further £19,000.

So `financial.net_worth` — cash minus outstanding loan — is published beside the
headline everywhere the headline appears, and the report warns when a run is
sitting on the floor. Net worth is unclamped and signed, so it says how far under
a company is when company value can only say *that* it is.

`growth.value_growth` is also published, which subtracts the starting value so
scenarios beginning with different capital stay comparable.

Everything else is still computed, still published, and now honestly framed:
description, not score.

## Aggregation

Confidence intervals are Student-t on the mean, from a small table of critical
values — no bootstrap, no RNG, no SciPy. For 3–10 seeds the t-interval is both
defensible and exactly reproducible. Above 60 degrees of freedom it falls back to
the normal approximation; between tabulated points it uses the nearest smaller value,
which gives the wider (more conservative) interval.

Run-level aggregates pool **per-episode** values rather than averaging per-scenario
means, so a scenario run with more seeds is not silently down-weighted.

## Leaderboard views

Three, because one axis cannot serve every reader:

- **Company value** — ranked by mean, always beside median/best/worst/CI/CV.
- **Cost-constrained** — company value per dollar. Models with no published price
  are *omitted with a note*, never shown as free.
- **Fixed inference budget** — company value per million tokens.
  Provider-independent, so local and hosted models rank on the same axis.

Rows are grouped by **agent configuration digest**. Rows with different digests are
separated with an explanation: comparing a stateful 256k-memory run against a
stateless one is not comparing two models.
