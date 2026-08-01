# Providers

Five adapters ship, behind one interface. The benchmark does not know or care which
vendor answered.

| Name | Endpoint | Auth env var |
|---|---|---|
| `anthropic` | `POST /v1/messages` | `ANTHROPIC_API_KEY` |
| `openai` | `POST /v1/chat/completions` | `OPENAI_API_KEY` |
| `openrouter` | OpenAI-compatible | `OPENROUTER_API_KEY` |
| `local` | any OpenAI-compatible endpoint | optional |
| `codex` | the local `codex` CLI (subprocess) | none — uses its own login |
| `heuristic` / `mock` | none — no network | none |

## The interface

```python
class Provider:
    def generate(self, messages, params) -> Completion
    def stream(self, messages, params) -> Iterator[str]
    def cost(self, usage) -> float
    def token_count(self, text) -> int
    def metadata(self) -> dict
    def capabilities(self) -> ProviderCapabilities
```

`capabilities()` is the part that matters most, and it is not decoration.

## Capability negotiation

A run declares its inference parameters; the provider declares what the model
accepts; a mismatch **fails the run before it starts**.

This exists because several current frontier models reject `temperature`, `top_p`
and `top_k` outright, and reject fixed thinking-token budgets. Dropping an
unsupported parameter silently would leave the manifest claiming a setting that had
no effect — a reproducibility claim the run cannot back up. So:

```
UnsupportedParameterError: model 'claude-opus-5' does not accept 'temperature';
leave it unset to use the provider default
```

`InferenceParams.temperature` defaults to `None`, meaning *do not send it* — which
is materially different from sending `0.0`. The report distinguishes "left at the
provider default" from "this model rejects the parameter".

## Thinking budgets

The benchmark's five levels are mapped per provider:

| Budget | Anthropic | OpenAI-family |
|---|---|---|
| `none` | `thinking: disabled` (where permitted) | `reasoning_effort: minimal` |
| `short` | adaptive, `effort: low` | `low` |
| `medium` | adaptive, `effort: medium` | `medium` |
| `long` | adaptive, `effort: high` | `high` |
| `unlimited` | adaptive, `effort: max` | `high` |

Notes that affect interpretation:

- Anthropic's Fable/Mythos family cannot disable thinking at all; requesting `none`
  is refused rather than silently upgraded.
- Anthropic never returns raw reasoning. The adapter requests
  `display: "summarized"` so the trace records something, and sets
  `reasoning_opaque` so the `reasoning_tokens` metric is read correctly — zero there
  does not mean no reasoning happened.

## Per-adapter notes

**`anthropic`** — sets `output_config.effort`; refuses `budget_tokens`, which is
removed on current models. A `stop_reason: "refusal"` is recorded as a real turn
outcome (no actions), not a transport error, so the episode continues and the event
is visible in the trace.

**`openai`** — reasoning models take `max_completion_tokens` and `reasoning_effort`
and reject sampling parameters; the adapter detects this by model-name family, or by
an explicit `reasoning_model` option.

**`openrouter`** — subclasses the OpenAI adapter. Two deliberate choices:
`provider.allow_fallbacks` is pinned off by default, because OpenRouter otherwise
routes the same model to different upstream hosts between requests and a benchmark
that silently changed hosts mid-run is not measuring one thing; and sampling
parameters are reported as *unsupported* because OpenRouter accepts them for every
model and drops those the upstream rejects — accepting them would record a parameter
that may have had no effect. `reported_cost()` prefers OpenRouter's own per-request
cost figure over the local price table.

**`local`** — covers vLLM, llama.cpp, Ollama's compatibility layer, LM Studio, TGI,
SGLang. Capabilities are *explicitly configured* rather than inferred, because a
local build's capabilities are a fact about the deployment and recording a guess
would defeat the manifest's purpose. `extra_body` passes server-specific knobs
through and is recorded.

**`codex`** — runs a model through the locally installed Codex CLI rather than
over HTTP. No API key and no per-minute rate limit, which makes it the cheapest
way to exercise the whole loop against a real model while developing: the free
tiers of hosted routers rate-limit after a handful of requests, which is enough
to test one turn and not enough to test an episode.

**Codex runs are not model scores**, and the adapter says so in its metadata
rather than leaving it to a reader. A coding harness is not a neutral pipe: it
prepends roughly 13,000 tokens of its own system prompt (measured against a
trivial prompt), it may use tools, and it may retry internally. What plays the
game is *this model inside Codex*, which is a different agent from the same model
behind an API — precisely the model-versus-scaffolding confound the benchmark
exists to keep visible. `capabilities()` therefore claims nothing tunable, and
`cost()` reports zero with `pricing_known: false` rather than inventing a figure
for what is billed as a subscription.

One failure mode is worth knowing because the exit status lies about it: codex
reports "Selected model is at capacity" through its event stream and *still exits
non-zero*, so classifying every non-zero exit as permanent turns a busy server
into a failed episode. The adapter reads the message out of the event stream and
retries capacity, rate-limit, 5xx and timeout failures while refusing to retry an
unknown model or a missing login.

**`heuristic`** — a documented rule-based baseline, not a model. It plays using only
the *text of the prompt*, parsing the observation back out of it: if the heuristic
can play, the prompt provably contains everything an agent needs and there is no
hidden channel. Publishing model scores without a baseline is close to meaningless —
a reader cannot otherwise tell whether a result reflects strategy or is what any
rule-follower achieves on that map. See [baseline.md](baseline.md).

## Cost

Prices are in `providers/pricing.py` with a recorded `PRICING_AS_OF` date. A run
stores the prices it used, so historical results are never silently re-priced.

A model with no published price reports **zero cost** and `pricing_known: false`.
Local inference is not free, but its cost is electricity and hardware rather than
per-token billing, so reporting a fabricated dollar figure would be worse than
reporting none. The cost leaderboard omits such models *with a note*; the
fixed-token-budget leaderboard is the axis on which they can be compared.

## What is verified, and what a real key would add

The provider path is tested in three layers, and it is worth being precise about
where each one stops.

| Layer | Covers | Where |
|---|---|---|
| Request construction | The exact body for each model family: system lifted out, effort mapping, sampling parameters present or absent | `tests/test_providers.py` |
| HTTP round trip | Response parsing, thinking blocks, usage and cached tokens, cost, refusals, 429/500 retries, non-retryable 400, malformed bodies, and a whole episode driven over HTTP | `tests/test_provider_http.py`, against a local stand-in server |
| Real provider | Everything below | needs a key |

The stand-in server is a real socket serving real response shapes, so the bytes
the benchmark puts on the wire are under test. Four things it cannot settle,
because they are facts about the vendor rather than about this code:

1. **That the API accepts our request body.** The highest-risk unknown. If
   `thinking: {type: "adaptive"}` alongside `output_config.effort` is not the
   accepted combination for a given model, every request returns 400 and the run
   fails immediately — loudly, at least, because a 400 is deliberately not
   retried.
2. **Whether a real model complies with the response format often enough.** The
   heuristic baseline proves the prompt is *complete*; it says nothing about
   whether a model returns parseable JSON. `decision_quality.parse_failure_rate`
   is the metric to read, and a high value means the prompt or the schema needs
   work, not that the model is bad.
3. **Rate limits and latency over a long episode.** 96 turns is 96 sequential
   requests; retry behaviour under a real 429 budget is only observable live.
4. **That the price table matches actual billing.** Costs are computed locally
   from `pricing.py`, so a stale price is a silently wrong cost column.

The `live-llm` CI job exists to settle 1 and 2 as cheaply as possible: three turns
against one scenario, asserting tokens were spent and at least one reply parsed.
It skips itself when no key is configured.

## Adding a provider

One file in `benchmark/providers/`, one line in `_FACTORIES`. Subclass `Provider`,
implement the six methods, and be honest in `capabilities()` — that is the only
place where a wrong answer silently corrupts a comparison.
