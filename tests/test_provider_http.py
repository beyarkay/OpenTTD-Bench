"""The provider HTTP path, against a stand-in server that speaks the real shapes.

Everything else about the providers is tested by inspecting request bodies. That
leaves the half that only runs when a server answers: response parsing, usage and
cost accounting, refusals, retries, and the runner's behaviour when a provider
fails. Those paths had never executed at all.

A local stdlib server is used rather than a mocked transport on purpose -- the
benchmark's request bodies are built by hand precisely so the exact bytes on the
wire are under test, and a mock that intercepts above the socket would not check
them. What is *not* proven here is that Anthropic accepts these bytes; only a real
key settles that. See ``benchmark/docs/providers.md``.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from benchmark.providers import create_provider
from benchmark.providers.base import InferenceParams, Message, ProviderRequestError, Usage

MESSAGES = [
    Message(role="system", content="you are playing a transport game"),
    Message(role="user", content='<state>{"turn": 1}</state>'),
]
PARAMS = InferenceParams(thinking="medium", max_output_tokens=1024)


def message_body(
    *,
    text: str = '{"actions": [{"action": "SkipTurn"}]}',
    thinking: str | None = None,
    stop_reason: str = "end_turn",
    input_tokens: int = 1200,
    output_tokens: int = 90,
    cached: int = 0,
    **extra,
) -> dict:
    """A response shaped like the Messages API returns."""
    content: list[dict] = []
    if thinking is not None:
        content.append({"type": "thinking", "thinking": thinking})
    content.append({"type": "text", "text": text})
    body = {
        "id": "msg_01ABC",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5",
        "content": content,
        "stop_reason": stop_reason,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": cached,
        },
    }
    body.update(extra)
    return body


class FakeAnthropic:
    """Serves a scripted sequence of responses and records what it was sent."""

    def __init__(self, script: list[tuple[int, dict | str, dict[str, str]]]) -> None:
        self.script = list(script)
        self.requests: list[dict] = []
        self.paths: list[str] = []
        self.headers: list[dict[str, str]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - required name
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length).decode("utf-8")
                outer.paths.append(self.path)
                outer.headers.append(dict(self.headers.items()))
                try:
                    outer.requests.append(json.loads(raw))
                except json.JSONDecodeError:
                    outer.requests.append({"__unparseable__": raw})

                status, body, extra_headers = (
                    outer.script.pop(0) if outer.script else (200, message_body(), {})
                )
                payload = body if isinstance(body, str) else json.dumps(body)
                encoded = payload.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.send_header("request-id", "req_test_123")
                for name, value in extra_headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *args) -> None:  # keep the test output readable
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "FakeAnthropic":
        self._thread.start()
        return self

    def __exit__(self, *exception: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"


def anthropic(server: FakeAnthropic, model: str = "claude-opus-5", **options):
    return create_provider(
        "anthropic",
        model,
        base_url=server.base_url,
        api_key_env="FAKE_ANTHROPIC_KEY",
        **options,
    )


@pytest.fixture(autouse=True)
def _api_key(monkeypatch):
    monkeypatch.setenv("FAKE_ANTHROPIC_KEY", "test-key-not-real")


class TestSuccessfulCompletion:
    def test_text_usage_and_metadata_are_read_from_the_response(self):
        with FakeAnthropic([(200, message_body(), {})]) as server:
            completion = anthropic(server).generate(MESSAGES, PARAMS)

        assert completion.text == '{"actions": [{"action": "SkipTurn"}]}'
        assert completion.usage.input_tokens == 1200
        assert completion.usage.output_tokens == 90
        assert completion.finish_reason == "end_turn"
        assert completion.request_id == "req_test_123"
        assert completion.attempts == 1
        assert completion.latency_ms >= 0

    def test_thinking_blocks_become_recorded_reasoning(self):
        body = message_body(thinking="I should wait a turn.")
        with FakeAnthropic([(200, body, {})]) as server:
            completion = anthropic(server).generate(MESSAGES, PARAMS)

        assert completion.reasoning == "I should wait a turn."
        # Reasoning must not leak into the text the parser sees, or a summary
        # sentence could be mistaken for the action payload.
        assert "I should wait" not in completion.text

    def test_cached_input_tokens_are_accounted_separately(self):
        body = message_body(input_tokens=2000, cached=1500)
        with FakeAnthropic([(200, body, {})]) as server:
            provider = anthropic(server)
            completion = provider.generate(MESSAGES, PARAMS)

        assert completion.usage.cached_input_tokens == 1500
        # Cached input is cheaper, so the cost must be below the uncached price.
        uncached = provider.cost(Usage(input_tokens=2000, output_tokens=90))
        assert 0 < provider.cost(completion.usage) < uncached

    def test_the_request_on_the_wire_is_what_the_manifest_claims(self):
        with FakeAnthropic([(200, message_body(), {})]) as server:
            anthropic(server).generate(MESSAGES, PARAMS)
            sent = server.requests[0]
            # HTTP header names are case-insensitive and urllib capitalises them
            # on the way out, so compare in one case rather than as sent.
            headers = {name.lower(): value for name, value in server.headers[0].items()}
            path = server.paths[0]

        assert path == "/v1/messages"
        assert headers["x-api-key"] == "test-key-not-real"
        assert headers["anthropic-version"]
        assert sent["model"] == "claude-opus-5"
        assert sent["max_tokens"] == 1024
        assert sent["system"] == MESSAGES[0].content
        assert [m["role"] for m in sent["messages"]] == ["user"]
        assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert sent["output_config"] == {"effort": "medium"}
        # This model rejects sampling parameters, so they must be absent rather
        # than sent-and-ignored; the manifest says they were never set.
        assert "temperature" not in sent
        assert "top_p" not in sent

    def test_older_models_do_send_temperature(self):
        with FakeAnthropic([(200, message_body(), {})]) as server:
            provider = anthropic(server, model="claude-3-5-sonnet-20241022")
            provider.generate(MESSAGES, InferenceParams(temperature=0.0, thinking="none"))
            sent = server.requests[0]

        assert sent["temperature"] == 0.0
        assert "output_config" not in sent


class TestRefusal:
    def test_a_refusal_is_a_recorded_turn_not_a_transport_error(self):
        body = message_body(
            text="", stop_reason="refusal", stop_details={"category": "policy"}
        )
        with FakeAnthropic([(200, body, {})]) as server:
            completion = anthropic(server).generate(MESSAGES, PARAMS)

        assert completion.finish_reason == "refusal"
        # The synthesised payload must parse, so the episode continues with an
        # empty turn rather than dying on an unparseable response.
        from benchmark.benchmark_runner.parsing import parse_response

        parsed = parse_response(completion.text)
        assert parsed.ok
        assert parsed.actions == ()
        assert "declined" in parsed.thoughts


class TestRetries:
    def test_a_rate_limit_is_retried_and_counted(self):
        script = [
            (429, {"error": {"message": "rate limited"}}, {"Retry-After": "0"}),
            (200, message_body(), {}),
        ]
        with FakeAnthropic(script) as server:
            completion = anthropic(server).generate(MESSAGES, PARAMS)

        assert completion.attempts == 2
        assert completion.text

    def test_server_errors_are_retried(self):
        script = [
            (503, {"error": {"message": "overloaded"}}, {}),
            (500, {"error": {"message": "internal"}}, {}),
            (200, message_body(), {}),
        ]
        with FakeAnthropic(script) as server:
            completion = anthropic(server, max_attempts=4).generate(MESSAGES, PARAMS)

        assert completion.attempts == 3

    def test_retries_are_bounded_and_the_failure_says_why(self):
        script = [(503, {"error": {"message": "overloaded"}}, {})] * 3
        with FakeAnthropic(script) as server:
            with pytest.raises(ProviderRequestError) as caught:
                anthropic(server, max_attempts=3).generate(MESSAGES, PARAMS)

        assert caught.value.status == 503
        assert caught.value.retryable is True
        assert "503" in str(caught.value)

    def test_a_bad_request_is_not_retried(self):
        """A 400 means the request body is wrong. Retrying it wastes money and
        time, and hides the bug behind a slower failure."""
        script = [(400, {"error": {"message": "unexpected field"}}, {})] * 3
        with FakeAnthropic(script) as server:
            with pytest.raises(ProviderRequestError) as caught:
                anthropic(server, max_attempts=3).generate(MESSAGES, PARAMS)
            attempts = len(server.requests)

        assert attempts == 1
        assert caught.value.retryable is False
        assert "unexpected field" in str(caught.value)

    def test_a_malformed_body_is_reported_clearly(self):
        with FakeAnthropic([(200, "this is not json", {})]) as server:
            with pytest.raises(ProviderRequestError, match="JSON"):
                anthropic(server).generate(MESSAGES, PARAMS)


@pytest.fixture
def _stub_environment(monkeypatch):
    """These tests drive the provider over HTTP; the game is not the subject."""
    import benchmark.benchmark_runner.runner as runner_module
    from stub_environment import StubEnvironment

    monkeypatch.setattr(
        runner_module, "create_environment", lambda **options: StubEnvironment(**options)
    )


@pytest.mark.usefixtures("_stub_environment")
class TestEpisodeAgainstAModelShapedServer:
    """A whole episode driven over HTTP, which is the closest thing to a real run
    that does not need credentials."""

    def _config(self, tmp_path, base_url, turns=3):
        from benchmark.benchmark_runner.config import AgentConfig, ProviderConfig, RunConfig

        return RunConfig(
            run_name="http",
            provider=ProviderConfig(
                name="anthropic",
                model="claude-opus-5",
                options={"base_url": base_url, "api_key_env": "FAKE_ANTHROPIC_KEY"},
            ),
            inference=InferenceParams(thinking="medium", max_output_tokens=1024),
            agent=AgentConfig(parse_retries=1),
            scenarios=("startup_classic",),
            seeds=(0,),
            max_turns=turns,
            output_dir=str(tmp_path),
        )

    def test_a_full_episode_records_usage_and_cost(self, tmp_path):
        from benchmark.benchmark_runner.runner import BenchmarkRunner
        from benchmark.core.jsonio import read_json

        body = message_body(
            text=json.dumps({"thoughts": "wait", "actions": [{"action": "SkipTurn"}]}),
            thinking="Nothing worth building yet.",
        )
        with FakeAnthropic([(200, body, {})] * 12) as server:
            runner = BenchmarkRunner(self._config(tmp_path, server.base_url))
            summary = runner.run()
            sent = list(server.requests)
            runner.close()

        assert summary["episode_count"] == 1
        assert summary["failed_episode_count"] == 0
        # Usage and cost come from the response, not from an estimate.
        assert summary["usage"]["input_tokens"] == 1200 * 3
        assert summary["usage"]["output_tokens"] == 90 * 3
        assert summary["cost_usd"] > 0

        # Every turn sent a prompt carrying the observation, and recorded the
        # reasoning the model returned.
        assert len(sent) == 3
        for request in sent:
            assert "<state>" in request["messages"][0]["content"]

        run_dir = sorted(tmp_path.glob("*/"))[0]
        turn = read_json(run_dir / "episodes" / "startup_classic" / "seed-0" /
                         "turns" / "turn-0001" / "parsed_actions.json")
        assert turn["reasoning"] == "Nothing worth building yet."
        assert turn["validation"][0]["action"]["action"] == "SkipTurn"

    def test_a_provider_failure_fails_the_episode_rather_than_faking_a_turn(
        self, tmp_path
    ):
        """A run that quietly recorded an empty turn on an API error would put a
        fabricated data point on the leaderboard."""
        from benchmark.benchmark_runner.runner import BenchmarkRunner

        script = [(200, message_body(), {})] + [(400, {"error": {"message": "bad"}}, {})] * 4
        with FakeAnthropic(script) as server:
            runner = BenchmarkRunner(self._config(tmp_path, server.base_url))
            summary = runner.run()
            runner.close()

        assert summary["failed_episode_count"] == 1
        assert "400" in str(summary["failures"])

    def test_an_unparseable_model_reply_is_retried_then_recorded(self, tmp_path):
        """The repair path, driven over HTTP rather than by a scripted provider."""
        from benchmark.benchmark_runner.runner import BenchmarkRunner
        from benchmark.core.jsonio import read_json

        prose = message_body(text="I would like to build a railway, I think.")
        with FakeAnthropic([(200, prose, {})] * 12) as server:
            runner = BenchmarkRunner(self._config(tmp_path, server.base_url, turns=1))
            runner.run()
            requests = len(server.requests)
            runner.close()

        # One turn, one repair retry configured: two calls, both recorded.
        assert requests == 2
        run_dir = sorted(tmp_path.glob("*/"))[0]
        turn = read_json(run_dir / "episodes" / "startup_classic" / "seed-0" /
                         "turns" / "turn-0001" / "turn.json")
        assert turn["parse_ok"] is False
        assert turn["provider_calls"] == 2
        assert turn["parse_error"]
