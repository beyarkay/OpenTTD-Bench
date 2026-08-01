"""The Codex CLI as a provider.

Runs a model through a locally installed ``codex`` binary instead of over HTTP.
Useful because it needs no API key and has no per-minute rate limit, which makes
it the cheapest way to exercise the whole loop against a real model during
development.

**These runs are not model scores, and the adapter says so in its metadata.**
A coding harness is not a neutral pipe: it prepends its own substantial system
prompt (measured at roughly 13,000 tokens before any benchmark content), it may
decide to use tools, and it can retry or reformat on its own. What plays the game
is "this model inside Codex", which is a different agent from "this model behind
the Messages API" -- exactly the model-versus-scaffolding confound this benchmark
exists to keep visible. Use it to check that the harness works; use an API
provider to measure a model.

Transport is a subprocess rather than a socket:

* the prompt goes in on stdin, because a long observation would exceed a
  command-line argument limit;
* the reply is read from ``--output-last-message``, which yields the final
  message and nothing else -- far more robust than scraping the pretty-printed
  transcript;
* usage comes from the ``--json`` event stream's ``turn.completed`` event, so the
  numbers are the harness's own rather than an estimate.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Iterator

from .base import (
    Completion,
    InferenceParams,
    Message,
    Provider,
    ProviderCapabilities,
    ProviderConfigError,
    ProviderRequestError,
    Usage,
    estimate_tokens,
)

#: Flags that make a run reproducible and side-effect free. Every one of these is
#: load-bearing rather than defensive:
#:
#: ``--ephemeral``          do not persist a session file per turn
#: ``--skip-git-repo-check`` the benchmark's working directory is not the subject
#: ``--sandbox read-only``  the agent is answering a question, not editing a repo
#: ``--ignore-user-config`` a local ~/.codex/config.toml must not silently change
#:                          results on one machine and not another
#: ``--color never``        no escape codes in captured output
#: ``--json``               structured events, for real token counts
BASE_FLAGS: tuple[str, ...] = (
    "exec",
    "--ephemeral",
    "--skip-git-repo-check",
    "--sandbox",
    "read-only",
    "--ignore-user-config",
    "--color",
    "never",
    "--json",
)


#: Substrings marking a failure that waiting might fix. Codex reports upstream
#: capacity and rate problems through its event stream and still exits non-zero,
#: so exit status alone cannot tell "the servers are busy" apart from "that model
#: does not exist" -- and treating a capacity error as permanent fails an episode
#: that a short wait would have completed.
TRANSIENT_FRAGMENTS: tuple[str, ...] = (
    "at capacity",
    "rate limit",
    "rate_limit",
    "overloaded",
    "try again",
    "timed out",
    "timeout",
    "temporarily",
    "503",
    "502",
    "529",
)


def _is_transient(message: str) -> bool:
    lowered = message.lower()
    return any(fragment in lowered for fragment in TRANSIENT_FRAGMENTS)


class CodexProvider(Provider):
    """Drives a model through the local ``codex`` CLI."""

    name = "codex"

    def __init__(self, model: str = "gpt-5.6-luna", **options: Any) -> None:
        super().__init__(model, **options)
        self.binary = str(options.get("binary") or shutil.which("codex") or "codex")
        if shutil.which(self.binary) is None and not os.path.exists(self.binary):
            raise ProviderConfigError(
                f"the codex CLI was not found at {self.binary!r}. Install it, or pass "
                "binary=/path/to/codex in the provider options."
            )
        #: Generous by default: a turn includes the harness's own reasoning, and a
        #: timeout that fires mid-turn looks like a model failure rather than a
        #: configuration one.
        self.timeout = float(options.get("timeout", 300.0))
        self.working_dir = str(options.get("working_dir") or tempfile.gettempdir())
        self.extra_args: list[str] = list(options.get("extra_args") or [])

    # -- capabilities ------------------------------------------------------

    def capabilities(self) -> ProviderCapabilities:
        """Nothing is tunable through the CLI, and pretending otherwise would put
        a setting in the manifest that had no effect."""
        return ProviderCapabilities(
            supports_temperature=False,
            supports_top_p=False,
            supports_seed=False,
            supports_json_mode=False,
            supports_thinking=False,
            supports_streaming=False,
            # The harness decides how much to reason and does not report a
            # separate visible trace, so zero reasoning tokens is not evidence
            # that no reasoning happened.
            reasoning_opaque=True,
        )

    # -- generation --------------------------------------------------------

    @staticmethod
    def _render(messages: list[Message]) -> str:
        """Flatten the message list into one prompt.

        The CLI has no system/user split, so roles are marked in the text. This
        is a real difference from the API providers and is recorded in the
        provider metadata rather than hidden.
        """
        parts: list[str] = []
        for message in messages:
            if message.role == "system":
                parts.append(message.content)
            else:
                parts.append(message.content)
        return "\n\n".join(part for part in parts if part.strip())

    def _command(self, output_file: str) -> list[str]:
        return [
            self.binary,
            *BASE_FLAGS,
            "--model",
            self.model,
            "--output-last-message",
            output_file,
            *self.extra_args,
            "-",  # read the prompt from stdin
        ]

    def generate(self, messages: list[Message], params: InferenceParams) -> Completion:
        prompt = self._render(messages)
        started = time.monotonic()

        with tempfile.TemporaryDirectory(prefix="codex-bench-") as scratch:
            output_file = os.path.join(scratch, "last-message.txt")
            command = self._command(output_file)
            try:
                completed = subprocess.run(
                    command,
                    input=prompt.encode("utf-8"),
                    capture_output=True,
                    timeout=self.timeout,
                    cwd=self.working_dir,
                )
            except subprocess.TimeoutExpired:
                raise ProviderRequestError(
                    f"codex did not answer within {self.timeout:.0f}s",
                    retryable=True,
                ) from None
            except OSError as error:
                raise ProviderRequestError(f"could not run codex: {error}") from None

            stdout = completed.stdout.decode("utf-8", errors="replace")
            stderr = completed.stderr.decode("utf-8", errors="replace")

            if completed.returncode != 0:
                message = self._failure_message(stdout) or (
                    stderr.strip()[-400:] or stdout[-400:]
                )
                raise ProviderRequestError(
                    f"codex exited {completed.returncode}: {message}",
                    retryable=_is_transient(message),
                )

            text = ""
            if os.path.exists(output_file):
                with open(output_file, encoding="utf-8") as handle:
                    text = handle.read().strip()

        usage, thread_id = self._parse_events(stdout)
        if not text:
            # Fall back to the event stream before giving up: the file is the
            # normal path, but an empty file with a real message in the events
            # would otherwise look like an empty completion.
            text = self._last_agent_message(stdout)

        if not text:
            raise ProviderRequestError(
                "codex produced no final message; "
                f"stderr: {stderr.strip()[-300:] or '(empty)'}"
            )

        return Completion(
            text=text,
            reasoning="",
            usage=usage,
            latency_ms=int((time.monotonic() - started) * 1000),
            finish_reason="stop",
            request_id=thread_id,
            attempts=1,
            raw={"thread_id": thread_id, "command": command},
        )

    @staticmethod
    def _parse_events(stdout: str) -> tuple[Usage, str]:
        """Pull usage and the thread id out of the JSONL event stream."""
        usage = Usage()
        thread_id = ""
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "thread.started":
                thread_id = str(event.get("thread_id") or "")
            elif event.get("type") == "turn.completed":
                raw = event.get("usage") or {}
                usage = Usage(
                    # Includes the harness's own system prompt, which is large.
                    # Recorded as reported rather than adjusted: a guessed
                    # correction would be less honest than a documented total.
                    input_tokens=int(raw.get("input_tokens", 0) or 0),
                    output_tokens=int(raw.get("output_tokens", 0) or 0),
                    reasoning_tokens=int(raw.get("reasoning_output_tokens", 0) or 0),
                    cached_input_tokens=int(raw.get("cached_input_tokens", 0) or 0),
                )
        return usage, thread_id

    @staticmethod
    def _failure_message(stdout: str) -> str:
        """The error text codex reports through its event stream.

        Preferred over stderr because the useful sentence ("Selected model is at
        capacity") arrives as an event while stderr is often empty.
        """
        message = ""
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "error":
                message = str(event.get("message") or message)
            elif event.get("type") == "turn.failed":
                message = str((event.get("error") or {}).get("message") or message)
        return message

    @staticmethod
    def _last_agent_message(stdout: str) -> str:
        text = ""
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            item = event.get("item") or {}
            if item.get("type") == "agent_message":
                text = str(item.get("text") or text)
        return text

    def stream(self, messages: list[Message], params: InferenceParams) -> Iterator[str]:
        """Not a true stream; yields the final message once. See the base class."""
        yield self.generate(messages, params).text

    # -- accounting --------------------------------------------------------

    def cost(self, usage: Usage) -> float:
        """Zero, and ``pricing_known`` is false.

        Codex bills against a subscription rather than per token, so any dollar
        figure here would be invented. Reporting none is the honest answer; the
        token-budget leaderboard is where these runs can be compared.
        """
        return 0.0

    def token_count(self, text: str) -> int:
        return estimate_tokens(text)

    def version(self) -> str:
        try:
            result = subprocess.run(
                [self.binary, "--version"], capture_output=True, timeout=30
            )
            return result.stdout.decode("utf-8", errors="replace").strip()
        except (OSError, subprocess.SubprocessError):  # pragma: no cover
            return "unknown"

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "endpoint": f"{self.binary} exec",
            "harness": self.version(),
            "capabilities": self.capabilities().to_dict(),
            "extra_args": list(self.extra_args),
            "pricing": {"as_of": None, "pricing_known": False, "price": None},
            # Surfaced in the manifest so nobody reads one of these runs as a
            # measurement of the model itself.
            "comparability": (
                "Mediated by the Codex CLI, which prepends its own system prompt "
                "(~13k tokens), may use tools, and may retry internally. These runs "
                "measure the model *inside that harness* and are not comparable with "
                "API-provider runs of the same model."
            ),
            "prompt_shape": (
                "The CLI has no system/user split, so the benchmark's system and turn "
                "messages are concatenated into a single prompt."
            ),
        }
