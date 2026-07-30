"""Environments and the registry that resolves them by name.

Adding an environment means adding one entry to :data:`_FACTORIES`. Nothing else
in the benchmark needs to change, because everything above this package talks to
:class:`~benchmark.env.base.Environment` only.
"""

from __future__ import annotations

from typing import Callable

from .base import ActionOutcome, Environment, TurnReport

#: Lazy factories, so importing the registry does not import every adapter --
#: the OpenTTD adapter pulls in socket and subprocess machinery no ``sim`` run
#: needs.
_FACTORIES: dict[str, Callable[[], Environment]] = {}


def _register_sim() -> Environment:
    from .sim.adapter import SimEnvironment

    return SimEnvironment()


def _register_openttd() -> Environment:
    from .openttd.adapter import OpenTTDEnvironment

    return OpenTTDEnvironment()


_FACTORIES["sim"] = _register_sim
_FACTORIES["openttd"] = _register_openttd


def create_environment(name: str) -> Environment:
    """Instantiate the environment registered under ``name``."""
    try:
        factory = _FACTORIES[name]
    except KeyError:
        raise KeyError(
            f"unknown environment {name!r}; available: {', '.join(sorted(_FACTORIES))}"
        ) from None
    return factory()


def environment_names() -> list[str]:
    return sorted(_FACTORIES)


__all__ = [
    "ActionOutcome",
    "Environment",
    "TurnReport",
    "create_environment",
    "environment_names",
]
