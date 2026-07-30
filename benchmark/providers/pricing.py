"""Published per-token prices, used for cost reporting.

Prices move, and a leaderboard that silently re-prices historical runs is
misleading. So every entry carries the date it was recorded, every run stores the
prices it used in its manifest, and the cost-constrained leaderboard reports which
price table produced its numbers.

A model missing from this table is not an error: :func:`price_for` returns zero
and the run records ``pricing_known: false``, so a cost figure is never invented.
Local models legitimately have no per-token price.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: The date the prices below were last checked, ISO 8601.
PRICING_AS_OF = "2026-07-30"


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input_per_mtok: float
    output_per_mtok: float
    #: Price for tokens served from a prompt cache, when the provider offers one.
    cached_input_per_mtok: float | None = None

    def cost(self, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
        """Cost in dollars for the given token counts."""
        billable_input = max(0, input_tokens - cached_input_tokens)
        total = (
            billable_input * self.input_per_mtok + output_tokens * self.output_per_mtok
        ) / 1_000_000
        if cached_input_tokens and self.cached_input_per_mtok is not None:
            total += cached_input_tokens * self.cached_input_per_mtok / 1_000_000
        elif cached_input_tokens:
            # No published cache price: bill cached tokens at the full input rate
            # rather than making them free, so cost is never understated.
            total += cached_input_tokens * self.input_per_mtok / 1_000_000
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_per_mtok": self.input_per_mtok,
            "output_per_mtok": self.output_per_mtok,
            "cached_input_per_mtok": self.cached_input_per_mtok,
        }


#: Keyed by ``"<provider>:<model>"``.
PRICES: dict[str, Price] = {
    # -- Anthropic ---------------------------------------------------------
    "anthropic:claude-fable-5": Price(10.00, 50.00, 1.00),
    "anthropic:claude-opus-5": Price(5.00, 25.00, 0.50),
    "anthropic:claude-opus-4-8": Price(5.00, 25.00, 0.50),
    "anthropic:claude-opus-4-7": Price(5.00, 25.00, 0.50),
    "anthropic:claude-opus-4-6": Price(5.00, 25.00, 0.50),
    "anthropic:claude-sonnet-5": Price(3.00, 15.00, 0.30),
    "anthropic:claude-sonnet-4-6": Price(3.00, 15.00, 0.30),
    "anthropic:claude-haiku-4-5": Price(1.00, 5.00, 0.10),
}

#: Substring rules applied when an exact key is absent. Ordered most specific
#: first. Lets a dated snapshot ID inherit its family's price without needing an
#: entry per snapshot.
PRICE_PATTERNS: tuple[tuple[str, str, Price], ...] = (
    ("anthropic", "claude-fable", Price(10.00, 50.00, 1.00)),
    ("anthropic", "claude-mythos", Price(10.00, 50.00, 1.00)),
    ("anthropic", "claude-opus", Price(5.00, 25.00, 0.50)),
    ("anthropic", "claude-sonnet", Price(3.00, 15.00, 0.30)),
    ("anthropic", "claude-haiku", Price(1.00, 5.00, 0.10)),
)


def price_for(provider: str, model: str) -> Price | None:
    """Look up the price for a model, or ``None`` when it is unknown."""
    exact = PRICES.get(f"{provider}:{model}")
    if exact is not None:
        return exact
    lowered = model.lower()
    for pattern_provider, fragment, price in PRICE_PATTERNS:
        if provider == pattern_provider and fragment in lowered:
            return price
    return None


def pricing_metadata(provider: str, model: str) -> dict[str, Any]:
    """Pricing block for the run manifest.

    ``pricing_known`` false means every cost figure in the run is zero because no
    price was available -- not because the run was free.
    """
    price = price_for(provider, model)
    return {
        "as_of": PRICING_AS_OF,
        "pricing_known": price is not None,
        "price": price.to_dict() if price else None,
    }
