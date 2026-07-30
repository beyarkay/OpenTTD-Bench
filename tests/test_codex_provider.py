"""The Codex CLI provider.

The subprocess is faked with a stub script, so these run anywhere and in
milliseconds. What they defend is mostly honesty: a coding harness is not a
neutral pipe, and the adapter has to say so rather than let one of these runs be
read as a model score.
"""

from __future__ import annotations

import json
import os
import stat
import textwrap

import pytest

from benchmark.providers.base import (
    InferenceParams,
    Message,
    ProviderConfigError,
    ProviderRequestError,
)
from benchmark.providers.codex import BASE_FLAGS, CodexProvider

MESSAGES = [
    Message(role="system", content="SYSTEM PROMPT HERE"),
    Message(role="user", content="<state>{}</state>"),
]
PARAMS = InferenceParams(thinking="none", max_output_tokens=2048)

EVENTS = [
    {"type": "thread.started", "thread_id": "th_abc123"},
    {"type": "turn.started"},
    {"type": "item.completed", "item": {"id": "item_0", "type": "agent_message",
                                        "text": '{"actions": []}'}},
    {"type": "turn.completed", "usage": {
        "input_tokens": 41133, "cached_input_tokens": 28160,
        "cache_write_input_tokens": 0, "output_tokens": 2366,
        "reasoning_output_tokens": 1952}},
]


def make_stub(tmp_path, *, events=None, last_message='{"actions": []}',
              exit_code=0, stderr="", write_output=True):
    """A fake `codex` that replays a scripted event stream."""
    events = EVENTS if events is None else events
    lines = "\n".join(json.dumps(event) for event in events)
    script = tmp_path / "codex"
    script.write_text(
        textwrap.dedent(f"""\
        #!/usr/bin/env python3
        import sys, pathlib
        args = sys.argv[1:]
        sys.stdin.buffer.read()          # the prompt arrives on stdin
        pathlib.Path({str(tmp_path / "argv.json")!r}).write_text(__import__("json").dumps(args))
        if {write_output!r} and "--output-last-message" in args:
            target = args[args.index("--output-last-message") + 1]
            pathlib.Path(target).write_text({last_message!r})
        sys.stdout.write({lines!r} + "\\n")
        sys.stderr.write({stderr!r})
        sys.exit({exit_code})
        """),
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def recorded_argv(tmp_path) -> list[str]:
    return json.loads((tmp_path / "argv.json").read_text())


class TestInvocation:
    def test_a_missing_binary_says_how_to_fix_it(self, tmp_path):
        with pytest.raises(ProviderConfigError, match="codex CLI was not found"):
            CodexProvider("gpt-5.6-luna", binary=str(tmp_path / "nope"))

    def test_the_command_pins_reproducibility_and_safety_flags(self, tmp_path):
        provider = CodexProvider("gpt-5.6-luna", binary=make_stub(tmp_path))
        provider.generate(MESSAGES, PARAMS)
        argv = recorded_argv(tmp_path)

        for flag in BASE_FLAGS:
            assert flag in argv, flag
        # A local config file must not silently change results between machines,
        # and the agent is answering a question rather than editing a repository.
        assert "--ignore-user-config" in argv
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        assert argv[argv.index("--model") + 1] == "gpt-5.6-luna"
        assert argv[-1] == "-", "the prompt must arrive on stdin, not as an argument"

    def test_both_messages_reach_the_prompt(self, tmp_path):
        """The CLI has no system/user split, so nothing may be dropped."""
        provider = CodexProvider("gpt-5.6-luna", binary=make_stub(tmp_path))
        rendered = provider._render(MESSAGES)
        assert "SYSTEM PROMPT HERE" in rendered
        assert "<state>{}</state>" in rendered


class TestResponseHandling:
    def test_the_final_message_and_usage_are_read(self, tmp_path):
        provider = CodexProvider("gpt-5.6-luna", binary=make_stub(tmp_path))
        completion = provider.generate(MESSAGES, PARAMS)

        assert completion.text == '{"actions": []}'
        assert completion.usage.input_tokens == 41133
        assert completion.usage.output_tokens == 2366
        assert completion.usage.reasoning_tokens == 1952
        assert completion.usage.cached_input_tokens == 28160
        assert completion.request_id == "th_abc123"
        assert completion.attempts == 1

    def test_the_event_stream_is_a_fallback_for_the_message_file(self, tmp_path):
        """An empty output file with a real message in the events would otherwise
        look like the model said nothing."""
        provider = CodexProvider(
            "gpt-5.6-luna", binary=make_stub(tmp_path, write_output=False)
        )
        assert provider.generate(MESSAGES, PARAMS).text == '{"actions": []}'

    def test_no_final_message_is_an_error_not_an_empty_completion(self, tmp_path):
        events = [event for event in EVENTS if event["type"] != "item.completed"]
        provider = CodexProvider(
            "gpt-5.6-luna",
            binary=make_stub(tmp_path, events=events, write_output=False, stderr="boom"),
        )
        with pytest.raises(ProviderRequestError, match="no final message"):
            provider.generate(MESSAGES, PARAMS)

    def test_a_nonzero_exit_is_not_retried(self, tmp_path):
        """A failing exit is normally auth or an unknown model; retrying it just
        makes the real problem take longer to surface."""
        provider = CodexProvider(
            "gpt-5.6-luna",
            binary=make_stub(tmp_path, exit_code=1, stderr="unknown model"),
        )
        with pytest.raises(ProviderRequestError) as caught:
            provider.generate(MESSAGES, PARAMS)
        assert caught.value.retryable is False
        assert "unknown model" in str(caught.value)

    def test_a_capacity_error_is_retryable_and_quoted(self, tmp_path):
        """Codex reports upstream capacity problems through its event stream and
        still exits non-zero, so exit status alone would make a busy server look
        like a permanent misconfiguration and fail the episode."""
        events = [
            {"type": "thread.started", "thread_id": "th_1"},
            {"type": "error", "message": "Selected model is at capacity. Please try a different model."},
            {"type": "turn.failed",
             "error": {"message": "Selected model is at capacity. Please try a different model."}},
        ]
        provider = CodexProvider(
            "gpt-5.6-luna",
            binary=make_stub(tmp_path, events=events, exit_code=1, write_output=False),
        )
        with pytest.raises(ProviderRequestError) as caught:
            provider.generate(MESSAGES, PARAMS)
        assert caught.value.retryable is True
        assert "at capacity" in str(caught.value)

    def test_a_timeout_is_retryable(self, tmp_path):
        script = tmp_path / "slow-codex"
        script.write_text("#!/bin/sh\nsleep 5\n", encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        provider = CodexProvider("gpt-5.6-luna", binary=str(script), timeout=0.5)

        with pytest.raises(ProviderRequestError) as caught:
            provider.generate(MESSAGES, PARAMS)
        assert caught.value.retryable is True

    @pytest.mark.parametrize(
        "message, retryable",
        [
            ("Selected model is at capacity", True),
            ("rate limit exceeded", True),
            ("upstream returned 503", True),
            ("model 'nope' does not exist", False),
            ("not authenticated; run codex login", False),
        ],
    )
    def test_transient_failures_are_told_from_permanent_ones(self, message, retryable):
        from benchmark.providers.codex import _is_transient

        assert _is_transient(message) is retryable

    def test_malformed_event_lines_are_skipped(self, tmp_path):
        provider = CodexProvider("gpt-5.6-luna", binary=make_stub(tmp_path))
        usage, thread = provider._parse_events(
            'not json\n{"type": "thread.started", "thread_id": "t1"}\n{oops\n'
        )
        assert thread == "t1"
        assert usage.total_tokens == 0


class TestHonesty:
    def test_nothing_tunable_is_claimed(self, tmp_path):
        """Recording a temperature the CLI cannot set would put a setting in the
        manifest that had no effect."""
        capabilities = CodexProvider("gpt-5.6-luna", binary=make_stub(tmp_path)).capabilities()
        assert not capabilities.supports_temperature
        assert not capabilities.supports_top_p
        assert not capabilities.supports_seed
        assert not capabilities.supports_thinking
        assert capabilities.reasoning_opaque

    def test_sampling_parameters_are_refused(self, tmp_path):
        provider = CodexProvider("gpt-5.6-luna", binary=make_stub(tmp_path))
        from benchmark.providers.base import UnsupportedParameterError

        with pytest.raises(UnsupportedParameterError):
            provider.validate_params(InferenceParams(temperature=0.0, thinking="none"))

    def test_no_dollar_figure_is_invented(self, tmp_path):
        from benchmark.providers.base import Usage

        provider = CodexProvider("gpt-5.6-luna", binary=make_stub(tmp_path))
        assert provider.cost(Usage(input_tokens=10**6, output_tokens=10**6)) == 0.0
        assert provider.metadata()["pricing"]["pricing_known"] is False

    def test_the_metadata_warns_that_this_is_not_a_model_score(self, tmp_path):
        metadata = CodexProvider("gpt-5.6-luna", binary=make_stub(tmp_path)).metadata()
        note = metadata["comparability"].lower()
        assert "not comparable" in note
        assert "system prompt" in note
        assert metadata["harness"]
        assert metadata["prompt_shape"]
