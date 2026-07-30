"""Shared HTTP transport for provider adapters.

Standard library only, for the reasons set out in :mod:`benchmark.providers.base`.
Every adapter posts JSON through :func:`post_json`, so retry policy, timeout
handling and error classification are identical across providers -- which means a
comparison between two models is not quietly also a comparison between two
libraries' retry defaults.
"""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from .base import ProviderRequestError

#: Status codes worth retrying: rate limits, and transient server-side failures.
RETRYABLE_STATUSES: frozenset[int] = frozenset({408, 409, 429, 500, 502, 503, 504, 529})

DEFAULT_TIMEOUT_SECONDS = 600.0
DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_BACKOFF_SECONDS = 2.0


@dataclass
class HttpResponse:
    """A completed HTTP response."""

    status: int
    headers: dict[str, str]
    body: dict[str, Any]
    #: Number of attempts made, including the successful one.
    attempts: int
    #: Wall-clock duration of the whole call including retries, in milliseconds.
    elapsed_ms: int

    def header(self, name: str, default: str = "") -> str:
        """Case-insensitive header lookup."""
        lowered = name.lower()
        for key, value in self.headers.items():
            if key.lower() == lowered:
                return value
        return default


def build_ssl_context() -> ssl.SSLContext:
    """A TLS context that honours the environment's CA bundle.

    Some execution environments route egress through a proxy with its own CA.
    Respecting ``SSL_CERT_FILE`` / ``REQUESTS_CA_BUNDLE`` lets the benchmark run
    there without ever disabling verification.
    """
    bundle = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if bundle and os.path.exists(bundle):
        return ssl.create_default_context(cafile=bundle)
    return ssl.create_default_context()


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff: float = DEFAULT_BACKOFF_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> HttpResponse:
    """POST ``payload`` as JSON and return the parsed response.

    Retries retryable statuses and connection errors with exponential backoff,
    honouring a ``Retry-After`` header when the server sends one. Raises
    :class:`ProviderRequestError` when every attempt fails; the exception's
    ``retryable`` flag tells the caller whether waiting longer might have helped.
    """
    body = json.dumps(payload).encode("utf-8")
    request_headers = {"Content-Type": "application/json", **headers}
    context = build_ssl_context()
    started = time.monotonic()

    last_error: ProviderRequestError | None = None
    for attempt in range(1, max_attempts + 1):
        request = urllib.request.Request(url, data=body, headers=request_headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
                raw = response.read().decode("utf-8")
                return HttpResponse(
                    status=response.status,
                    headers=dict(response.headers.items()),
                    body=_parse_body(raw, url),
                    attempts=attempt,
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                )
        except urllib.error.HTTPError as error:
            detail = _read_error_body(error)
            retryable = error.code in RETRYABLE_STATUSES
            last_error = ProviderRequestError(
                f"{url} returned HTTP {error.code}: {detail}",
                status=error.code,
                retryable=retryable,
            )
            if not retryable or attempt == max_attempts:
                raise last_error from None
            sleep(_retry_delay(error, attempt, backoff))
        except (urllib.error.URLError, TimeoutError, ssl.SSLError, ConnectionError) as error:
            last_error = ProviderRequestError(
                f"{url} could not be reached: {error}", retryable=True
            )
            if attempt == max_attempts:
                raise last_error from None
            sleep(backoff * (2 ** (attempt - 1)))

    raise last_error or ProviderRequestError(f"{url} failed with no recorded error")


def _parse_body(raw: str, url: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ProviderRequestError(
            f"{url} returned a body that is not JSON: {raw[:400]!r} ({error})"
        ) from None
    if not isinstance(parsed, dict):
        raise ProviderRequestError(f"{url} returned {type(parsed).__name__}, expected an object")
    return parsed


def _read_error_body(error: urllib.error.HTTPError) -> str:
    """Best-effort extraction of a useful message from an error response."""
    try:
        raw = error.read().decode("utf-8", errors="replace")
    except Exception:  # pragma: no cover - defensive
        return error.reason if isinstance(error.reason, str) else str(error.reason)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw[:600]
    if isinstance(parsed, dict):
        detail = parsed.get("error")
        if isinstance(detail, dict):
            return str(detail.get("message") or detail)
        if isinstance(detail, str):
            return detail
        if "message" in parsed:
            return str(parsed["message"])
    return raw[:600]


def _retry_delay(error: urllib.error.HTTPError, attempt: int, backoff: float) -> float:
    """Seconds to wait before the next attempt.

    A server-supplied ``Retry-After`` wins over local backoff, but is capped so a
    hostile or buggy header cannot stall a benchmark run indefinitely.
    """
    retry_after = error.headers.get("Retry-After") if error.headers else None
    if retry_after:
        try:
            return min(120.0, max(0.0, float(retry_after)))
        except ValueError:
            pass
    return backoff * (2 ** (attempt - 1))


def require_env(name: str, *, provider: str) -> str:
    """Read a required environment variable, or explain what is missing."""
    from .base import ProviderConfigError

    value = os.environ.get(name, "").strip()
    if not value:
        raise ProviderConfigError(
            f"the {provider} provider needs the {name} environment variable to be set"
        )
    return value
