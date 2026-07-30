# Scoring methodology

## Principles

1. **Objective metrics are the product.** 143 metrics across twelve categories are
   computed and published independently. Any specific claim about a model should
   cite the metric that supports it.
2. **No single scalar is the target.** A composite score exists for convenience.
   It is versioned, its formula is published with every run, and no leaderboard
   renders it without its constituents.
3. **Subjective metrics are quarantined.** Eight heuristics are computed and
   published, in their own section, with their operational definitions attached, and
   excluded from the composite.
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
| subjective | 8 | Documented heuristics, excluded from the composite |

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

## Composite score

Version: **CompositeScore-v1**. A transparent weighted sum of 15 normalised
objective metrics in six groups:

| Group | Weight | Metrics |
|---|---|---|
| financial | 0.30 | value growth, operating margin, ROI |
| logistics | 0.20 | cargo delivered, route validity, station utilisation |
| efficiency | 0.15 | construction efficiency, vehicle lifetime utilisation |
| growth | 0.15 | CAGR, time to first delivery |
| robustness | 0.10 | survived, recovery after closure, cash-crisis turns |
| decision_quality | 0.10 | repeated rejections, thrashing, parse failures |

Normalisation uses **fixed documented anchors**, not cohort percentiles. Percentile
scoring would mean a model's score changed when unrelated models were added to the
leaderboard, which is incompatible with reproducibility. Transforms are `unit`,
`linear`, `log` (for money and volume, which span orders of magnitude),
`inverse_unit`, `inverse_linear` and `ratio_around_one`.

A missing metric contributes zero rather than being skipped, so the score always
sits on the same 0–1 scale and a run measured in less detail cannot look better than
one measured in full.

Changing any weight or anchor requires a **new version string**. Old results keep
their recorded version, so a leaderboard can always say which formula produced a
number.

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

- **Composite** — ranked by mean, always beside median/best/worst/CI/CV and the
  composite's own constituent groups.
- **Cost-constrained** — composite per dollar. Models with no published price are
  *omitted with a note*, never shown as free.
- **Fixed inference budget** — composite per million tokens. Provider-independent,
  so local and hosted models rank on the same axis.

Rows are grouped by **agent configuration digest**. Rows with different digests are
separated with an explanation: comparing a stateful 256k-memory run against a
stateless one is not comparing two models.
