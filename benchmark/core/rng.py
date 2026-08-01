"""Deterministic, platform-independent random number generation.

Python's :mod:`random` is deterministic for a given interpreter, but its
guarantees are not part of the language spec, so a run recorded on one CPython
version could not be relied on to repeat on another. Anything in the harness that
needs randomness and must repeat exactly wants an RNG that is:

* identical on every platform and CPython version,
* cheap to serialise -- one 64-bit integer,
* *splittable*, so independent callers draw from independent streams and adding a
  draw in one place cannot shift the numbers another sees.

``DeterministicRNG`` implements SplitMix64, which satisfies all three. Its one
consumer today is the heuristic baseline, which must play a given observation the
same way every time to be usable as a floor.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Sequence, TypeVar

_MASK64 = (1 << 64) - 1
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15

T = TypeVar("T")


def seed_from_string(text: str) -> int:
    """Derive a stable 64-bit seed from arbitrary text.

    Uses BLAKE2b rather than :func:`hash`, whose output is randomised per
    process by ``PYTHONHASHSEED``.
    """
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & _MASK64


class DeterministicRNG:
    """A SplitMix64 generator with a serialisable single-integer state."""

    __slots__ = ("_state",)

    def __init__(self, seed: int | str) -> None:
        if isinstance(seed, str):
            seed = seed_from_string(seed)
        self._state = seed & _MASK64

    # -- state management -------------------------------------------------

    @property
    def state(self) -> int:
        """The full generator state, as one 64-bit integer."""
        return self._state

    def set_state(self, state: int) -> None:
        self._state = state & _MASK64

    def clone(self) -> "DeterministicRNG":
        """An independent generator that will produce the same future stream."""
        other = DeterministicRNG(0)
        other._state = self._state
        return other

    def split(self, label: str) -> "DeterministicRNG":
        """Derive a labelled child stream.

        The child depends on both the current state and the label, so
        ``rng.split("breakdowns")`` and ``rng.split("events")`` are independent,
        and neither is perturbed by how many numbers the other consumed.
        """
        mixed = (self._state ^ seed_from_string(label)) & _MASK64
        return DeterministicRNG(_mix64(mixed))

    # -- primitive draws --------------------------------------------------

    def next_u64(self) -> int:
        """Advance the state and return the next 64-bit output."""
        self._state = (self._state + _GOLDEN_GAMMA) & _MASK64
        return _mix64(self._state)

    def random(self) -> float:
        """A float in ``[0.0, 1.0)`` with 53 bits of entropy."""
        return (self.next_u64() >> 11) * (2.0**-53)

    def randint(self, low: int, high: int) -> int:
        """An integer in the inclusive range ``[low, high]``.

        Uses rejection sampling so the distribution is exactly uniform -- modulo
        bias would make results depend on the range in a way that is stable but
        subtly wrong when scenarios tune ranges.
        """
        if low > high:
            raise ValueError(f"empty range: [{low}, {high}]")
        span = high - low + 1
        if span & (span - 1) == 0:  # power of two: mask directly
            return low + (self.next_u64() & (span - 1))
        limit = (_MASK64 // span) * span
        while True:
            candidate = self.next_u64()
            if candidate < limit:
                return low + candidate % span

    def uniform(self, low: float, high: float) -> float:
        """A float in ``[low, high)``."""
        return low + (high - low) * self.random()

    def chance(self, probability: float) -> bool:
        """``True`` with the given probability."""
        if probability <= 0.0:
            return False
        if probability >= 1.0:
            return True
        return self.random() < probability

    def choice(self, items: Sequence[T]) -> T:
        """Pick one element uniformly."""
        if not items:
            raise ValueError("cannot choose from an empty sequence")
        return items[self.randint(0, len(items) - 1)]

    def weighted_choice(self, items: Sequence[T], weights: Sequence[float]) -> T:
        """Pick one element with probability proportional to its weight."""
        if len(items) != len(weights):
            raise ValueError("items and weights must be the same length")
        total = sum(weights)
        if total <= 0:
            return self.choice(items)
        threshold = self.random() * total
        cumulative = 0.0
        for item, weight in zip(items, weights):
            cumulative += weight
            if threshold < cumulative:
                return item
        return items[-1]

    def shuffled(self, items: Iterable[T]) -> list[T]:
        """A shuffled copy, via Fisher-Yates driven by this generator."""
        result = list(items)
        for index in range(len(result) - 1, 0, -1):
            swap = self.randint(0, index)
            result[index], result[swap] = result[swap], result[index]
        return result

    def sample(self, items: Sequence[T], count: int) -> list[T]:
        """``count`` distinct elements, order determined by this generator."""
        if count >= len(items):
            return self.shuffled(items)
        return self.shuffled(items)[:count]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"DeterministicRNG(state=0x{self._state:016x})"


def _mix64(value: int) -> int:
    """The SplitMix64 finaliser."""
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & _MASK64
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB & _MASK64
    return (value ^ (value >> 31)) & _MASK64
