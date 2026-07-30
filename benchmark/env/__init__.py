"""Environments and the registry that resolves them by name.

Adding an environment means adding one entry to :data:`_FACTORIES`. Nothing else
in the benchmark needs to change, because everything above this package talks to
:class:`~benchmark.env.base.Environment` only.
"""

from __future__ import annotations

from typing import Any, Callable

from .base import ActionOutcome, Environment, TurnReport

#: Lazy factories, so importing the registry does not import every adapter --
#: the OpenTTD adapter pulls in socket and subprocess machinery no ``sim`` run
#: needs.
_FACTORIES: dict[str, Callable[..., Environment]] = {}


def _register_sim(**options: Any) -> Environment:
    from .sim.adapter import SimEnvironment

    return SimEnvironment(**options)


def _register_openttd(**options: Any) -> Environment:
    from .openttd.adapter import OpenTTDEnvironment

    return OpenTTDEnvironment(**options)


_FACTORIES["sim"] = _register_sim
_FACTORIES["openttd"] = _register_openttd


def create_environment(name: str, **options: Any) -> Environment:
    """Instantiate the environment registered under ``name``.

    ``options`` come from the run configuration and are recorded in the manifest,
    because an environment configured differently is a different experiment. The
    OpenTTD adapter needs them to be reachable at all: its binary path, working
    directory and ``allow_preview`` acknowledgement have nowhere else to come from.
    """
    try:
        factory = _FACTORIES[name]
    except KeyError:
        raise KeyError(
            f"unknown environment {name!r}; available: {', '.join(sorted(_FACTORIES))}"
        ) from None
    return factory(**options)


def environment_names() -> list[str]:
    return sorted(_FACTORIES)


__all__ = [
    "ActionOutcome",
    "Environment",
    "TurnReport",
    "create_environment",
    "environment_names",
]
