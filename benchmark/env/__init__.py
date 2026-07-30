"""Environment types and the OpenTTD adapter.

There is one environment: real OpenTTD. There used to be a registry and a
reference simulator behind it, on the theory that the architecture should
generalise to other games by swapping an adapter. That theory cost more than it
returned -- a second implementation of a transport game is a second set of rules
that can disagree with the real one, and in practice its assumptions leaked into
shared code and broke the real path repeatedly. The benchmark measures OpenTTD.
"""

from __future__ import annotations

from typing import Any

from .base import ActionOutcome, EnvironmentError_, TurnReport


def create_environment(**options: Any) -> "OpenTTDEnvironment":
    """Build the OpenTTD environment.

    Kept as a function rather than a bare import so callers have one place to
    pass adapter options (binary path, working directory, admin port) that come
    from the run configuration.
    """
    from .openttd.adapter import OpenTTDEnvironment

    return OpenTTDEnvironment(**options)


__all__ = [
    "ActionOutcome",
    "EnvironmentError_",
    "TurnReport",
    "create_environment",
]
