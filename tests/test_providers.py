"""Provider adapter tests.

None of these touch the network. What they check is the part that silently
corrupts comparisons if it is wrong: whether a request body says what the run
manifest claims it says, and whether an unsupported parameter is refused rather
than quietly dropped.
"""

from __future__ import annotations

import pytest

from benchmark.providers import (
    InferenceParams,
    Message,
    ProviderCapabilities,
    Usage,
    create_provider,
    provider_names,
)
from benchmark.providers.base import UnsupportedParameterError, estimate_tokens
from benchmark.providers.pricing import PRICING_AS_OF, price_for

MESSAGES = [
    Message(role="system", content="you are playing a transport game"),
    Message(role="user", content="<state>{}</state>"),
]

#: Options each provider needs to be constructible without network, env vars, or
#: a particular binary being installed. The codex adapter checks that its CLI
#: exists, so the generic interface test points it at one that always does --
#: nothing here executes it.
CONSTRUCTOR_OPTIONS = {
    "local": {"base_url": "http://127.0.0.1:8000"},
    "codex": {"binary": "/bin/sh"},
}


def any_provider(name: str, model: str = "test-model", **options):
    return create_provider(name, model, **{**CONSTRUCTOR_OPTIONS.get(name, {}), **options})


class TestRegistry:
    def test_four_real_providers_are_registered(self):
        """Acceptance criterion 2: at least four providers behind one interface."""
        assert {"anthropic", "openai", "openrouter", "local"} <= set(provider_names())

    def test_unknown_provider_names_are_refused(self):
        with pytest.raises(KeyError, match="unknown provider"):
            create_provider("gpt-please", "x")

    def test_every_provider_implements_the_interface(self):
        for name in provider_names():
            provider = any_provider(name)
            for method in ("generate", "stream", "cost", "token_count", "metadata"):
                assert callable(getattr(provider, method)), f"{name}.{method}"
            assert isinstance(provider.capabilities(), ProviderCapabilities)
            metadata = provider.metadata()
            assert metadata["provider"] == name or name in ("mock", "heuristic")
            assert "capabilities" in metadata
            assert provider.config_digest()

    def test_token_estimation_is_provider_independent(self):
        """Memory budgets are only comparable if every provider counts the same."""
        text = "the quick brown fox " * 40
        counts = {any_provider(name).token_count(text) for name in provider_names()}
        assert counts == {estimate_tokens(text)}


class TestCapabilityNegotiation:
    def test_modern_anthropic_models_refuse_temperature(self):
        provider = create_provider("anthropic", "claude-opus-5")
        with pytest.raises(UnsupportedParameterError, match="temperature"):
            provider.validate_params(InferenceParams(temperature=0.0, thinking="medium"))

    def test_older_anthropic_models_accept_temperature(self):
        provider = create_provider("anthropic", "claude-3-5-sonnet-20241022")
        provider.validate_params(InferenceParams(temperature=0.0, thinking="none"))

    def test_always_thinking_models_refuse_thinking_none(self):
        provider = create_provider("anthropic", "claude-fable-5")
        with pytest.raises(UnsupportedParameterError, match="thinking"):
            provider.validate_params(InferenceParams(thinking="none"))

    def test_unset_is_distinct_from_zero(self):
        """``temperature=None`` means 'do not send it', which is not ``0.0``."""
        provider = create_provider("anthropic", "claude-opus-5")
        provider.validate_params(InferenceParams(temperature=None, thinking="medium"))
        payload = provider._build_payload(MESSAGES, InferenceParams(thinking="medium"))
        assert "temperature" not in payload

    def test_openai_reasoning_models_refuse_sampling(self):
        provider = create_provider("openai", "gpt-5.6")
        assert provider.is_reasoning_model
        with pytest.raises(UnsupportedParameterError):
            provider.validate_params(InferenceParams(top_p=0.9, thinking="medium"))

    def test_openrouter_reports_sampling_as_unsupported(self):
        """OpenRouter accepts sampling params for every model and drops the ones the
        upstream rejects, so accepting them would record a setting that may have had
        no effect."""
        provider = create_provider("openrouter", "anthropic/claude-opus-5")
        caps = provider.capabilities()
        assert not caps.supports_temperature
        assert not caps.supports_top_p

    def test_local_capabilities_are_configured_not_guessed(self):
        provider = any_provider("local", "qwen3-72b", supports_temperature=True)
        assert provider.capabilities().supports_temperature
        provider.validate_params(InferenceParams(temperature=0.2, thinking="none"))


class TestRequestConstruction:
    def test_anthropic_lifts_system_messages_out_of_the_turn_list(self):
        payload = create_provider("anthropic", "claude-opus-5")._build_payload(
            MESSAGES, InferenceParams(thinking="medium")
        )
        assert payload["system"] == MESSAGES[0].content
        assert [m["role"] for m in payload["messages"]] == ["user"]

    def test_anthropic_maps_thinking_budgets_onto_effort(self):
        provider = create_provider("anthropic", "claude-opus-5")
        seen = {}
        for budget in ("short", "medium", "long", "unlimited"):
            payload = provider._build_payload(MESSAGES, InferenceParams(thinking=budget))
            assert payload["thinking"] == {"type": "adaptive", "display": "summarized"}
            seen[budget] = payload["output_config"]["effort"]
        assert seen == {
            "short": "low",
            "medium": "medium",
            "long": "high",
            "unlimited": "max",
        }

    def test_anthropic_never_sends_a_thinking_token_budget(self):
        """``budget_tokens`` is rejected by current models; effort replaced it."""
        payload = create_provider("anthropic", "claude-opus-5")._build_payload(
            MESSAGES, InferenceParams(thinking="long")
        )
        assert "budget_tokens" not in payload.get("thinking", {})

    def test_openai_reasoning_models_use_max_completion_tokens(self):
        payload = create_provider("openai", "gpt-5.6")._build_payload(
            MESSAGES, InferenceParams(thinking="long", max_output_tokens=4096)
        )
        assert payload["max_completion_tokens"] == 4096
        assert "max_tokens" not in payload
        assert payload["reasoning_effort"] == "high"

    def test_openrouter_pins_routing_by_default(self):
        """A run that silently changed upstream host mid-episode is not one run."""
        payload = create_provider("openrouter", "anthropic/claude-opus-5")._build_payload(
            MESSAGES, InferenceParams(thinking="medium")
        )
        assert payload["provider"]["allow_fallbacks"] is False


class TestCost:
    def test_known_prices_produce_a_positive_cost(self):
        provider = create_provider("anthropic", "claude-opus-5")
        assert provider.cost(Usage(input_tokens=1_000_000, output_tokens=0)) > 0

    def test_local_endpoints_need_an_explicit_url(self):
        """Guessing localhost would silently benchmark whatever happened to answer."""
        from benchmark.providers.base import ProviderConfigError

        with pytest.raises(ProviderConfigError, match="base_url"):
            create_provider("local", "some-finetune")

    def test_unpriced_models_report_zero_and_say_so(self):
        """Better no number than a fabricated one; the report reads this flag."""
        provider = any_provider("local", "some-finetune")
        assert provider.cost(Usage(input_tokens=1_000_000, output_tokens=1_000_000)) == 0.0
        assert provider.metadata()["pricing"]["pricing_known"] is False

    def test_pricing_records_when_it_was_true(self):
        assert PRICING_AS_OF
        assert price_for("anthropic", "claude-opus-5") is not None
        assert price_for("anthropic", "no-such-model") is None


class TestScriptedProviders:
    def test_mock_replays_its_script_in_order(self):
        provider = any_provider("mock", "mock", responses=["one", "two"])
        params = InferenceParams(thinking="none")
        assert provider.generate(MESSAGES, params).text == "one"
        assert provider.generate(MESSAGES, params).text == "two"
        # Exhausted scripts repeat rather than fail, so "then idle forever" works.
        assert provider.generate(MESSAGES, params).text == "two"

    def test_mock_records_the_prompts_it_was_given(self):
        provider = any_provider("mock", "mock", responses=["{}"])
        provider.generate(MESSAGES, InferenceParams(thinking="none"))
        assert provider.calls[0][0].content == MESSAGES[0].content

    def test_heuristic_refuses_thinking_it_does_not_have(self):
        """A baseline that pretended to honour a thinking budget would misreport."""
        provider = any_provider("heuristic", "heuristic-v1")
        with pytest.raises(UnsupportedParameterError):
            provider.validate_params(InferenceParams(thinking="long"))
