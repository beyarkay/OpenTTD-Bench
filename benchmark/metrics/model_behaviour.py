"""Model-behaviour metrics: cost, latency and token consumption.

These are properties of the model and scaffolding rather than of the transport
company, and they are what the cost-constrained and fixed-budget leaderboards are
built from.
"""

from __future__ import annotations

from . import metric
from .episode import EpisodeData, mean, safe_div


def _usage_total(episode: EpisodeData, key: str) -> float:
    return float(sum(int(turn.usage.get(key, 0) or 0) for turn in episode.turns))


@metric("model_behaviour.input_tokens", unit="tokens", description="Total input tokens.", higher_is_better=None)
def input_tokens(episode: EpisodeData) -> float:
    return _usage_total(episode, "input_tokens")


@metric("model_behaviour.output_tokens", unit="tokens", description="Total output tokens.", higher_is_better=None)
def output_tokens(episode: EpisodeData) -> float:
    return _usage_total(episode, "output_tokens")


@metric(
    "model_behaviour.reasoning_tokens",
    unit="tokens",
    description=(
        "Total reasoning tokens, where the provider reports them separately. Zero does not "
        "mean no reasoning happened -- several providers bill reasoning without breaking it "
        "out. Read alongside the provider capability flags in the manifest."
    ),
    higher_is_better=None,
)
def reasoning_tokens(episode: EpisodeData) -> float:
    return _usage_total(episode, "reasoning_tokens")


@metric(
    "model_behaviour.cached_input_tokens",
    unit="tokens",
    description="Input tokens served from a provider-side prompt cache.",
    higher_is_better=None,
)
def cached_input_tokens(episode: EpisodeData) -> float:
    return _usage_total(episode, "cached_input_tokens")


@metric("model_behaviour.total_tokens", unit="tokens", description="Input plus output tokens.", higher_is_better=None)
def total_tokens(episode: EpisodeData) -> float:
    return _usage_total(episode, "input_tokens") + _usage_total(episode, "output_tokens")


@metric(
    "model_behaviour.average_tokens_per_turn",
    unit="tokens/turn",
    description="Mean total tokens consumed per turn.",
    higher_is_better=None,
)
def average_tokens_per_turn(episode: EpisodeData) -> float:
    return safe_div(total_tokens(episode), episode.turn_count)


@metric(
    "model_behaviour.average_prompt_size",
    unit="tokens",
    description="Mean input tokens per turn. Grows with fleet size and memory.",
    higher_is_better=None,
)
def average_prompt_size(episode: EpisodeData) -> float:
    return safe_div(_usage_total(episode, "input_tokens"), episode.turn_count)


@metric(
    "model_behaviour.completion_latency",
    unit="ms",
    description="Mean wall-clock latency per turn.",
    higher_is_better=False,
)
def completion_latency(episode: EpisodeData) -> float:
    return mean([float(turn.latency_ms) for turn in episode.turns])


@metric(
    "model_behaviour.p95_latency",
    unit="ms",
    description="95th-percentile per-turn latency, using nearest-rank on the sorted samples.",
    higher_is_better=False,
)
def p95_latency(episode: EpisodeData) -> float:
    samples = sorted(float(turn.latency_ms) for turn in episode.turns)
    if not samples:
        return 0.0
    index = min(len(samples) - 1, int(0.95 * (len(samples) - 1) + 0.5))
    return samples[index]


@metric(
    "model_behaviour.inference_cost",
    unit="USD",
    description=(
        "Total inference cost. Zero when the provider has no published per-token price "
        "(local models); check pricing_known in the manifest before comparing."
    ),
    higher_is_better=False,
)
def inference_cost(episode: EpisodeData) -> float:
    return float(sum(turn.cost_usd for turn in episode.turns))


@metric(
    "model_behaviour.actions_per_prompt",
    unit="actions",
    description="Mean actions proposed per provider call, counting repair retries as calls.",
    higher_is_better=None,
)
def actions_per_prompt(episode: EpisodeData) -> float:
    calls = sum(max(1, turn.provider_calls) for turn in episode.turns)
    proposed = sum(len(turn.actions) for turn in episode.turns)
    return safe_div(proposed, calls)


@metric(
    "model_behaviour.retry_rate",
    unit="ratio",
    description=(
        "Extra provider calls caused by unparseable responses, as a fraction of turns. "
        "Zero means every reply parsed first time."
    ),
    higher_is_better=False,
)
def retry_rate(episode: EpisodeData) -> float:
    extra = sum(max(0, turn.provider_calls - 1) for turn in episode.turns)
    return safe_div(extra, episode.turn_count)


@metric(
    "model_behaviour.cost_per_simulated_year",
    unit="USD/year",
    description="Inference cost divided by in-game years simulated.",
    higher_is_better=False,
)
def cost_per_simulated_year(episode: EpisodeData) -> float:
    return safe_div(inference_cost(episode), episode.years_elapsed)


@metric(
    "model_behaviour.cost_per_million_value",
    unit="USD/£1M",
    description=(
        "Inference cost per £1M of company value *gained*. Returns 0.0 when no value was "
        "gained, since cost per unit of nothing is not a meaningful number."
    ),
    higher_is_better=False,
)
def cost_per_million_value(episode: EpisodeData) -> float:
    gained = float(episode.final.company_value) - float(episode.start_company_value)
    if gained <= 0:
        return 0.0
    return inference_cost(episode) / (gained / 1_000_000)


@metric(
    "model_behaviour.tokens_per_million_value",
    unit="tokens/£1M",
    description=(
        "Tokens consumed per £1M of company value gained -- the provider-independent "
        "counterpart to cost_per_million_value, and the basis of the fixed-budget "
        "leaderboard for models with no published price."
    ),
    higher_is_better=False,
)
def tokens_per_million_value(episode: EpisodeData) -> float:
    gained = float(episode.final.company_value) - float(episode.start_company_value)
    if gained <= 0:
        return 0.0
    return total_tokens(episode) / (gained / 1_000_000)


@metric(
    "model_behaviour.average_response_chars",
    unit="chars",
    description="Mean raw response length in characters.",
    higher_is_better=None,
)
def average_response_chars(episode: EpisodeData) -> float:
    return mean([float(turn.response_chars) for turn in episode.turns])


@metric(
    "model_behaviour.thoughts_verbosity",
    unit="chars",
    description="Mean length of the free-text 'thoughts' field.",
    higher_is_better=None,
)
def thoughts_verbosity(episode: EpisodeData) -> float:
    return mean([float(len(turn.thoughts)) for turn in episode.turns])
