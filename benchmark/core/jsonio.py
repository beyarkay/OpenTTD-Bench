"""Canonical JSON serialisation.

Bit-for-bit reproducibility of on-disk artefacts requires that the *same*
logical value always produces the *same* bytes. Python's default ``json`` output
is not stable enough for that on its own:

* dict iteration order leaks insertion order into the bytes,
* ``float`` repr differences accumulate through arithmetic,
* ``NaN``/``Infinity`` are emitted as non-standard JSON.

``dumps`` here sorts keys, quantises floats to a fixed number of significant
decimals, and refuses non-finite values. Every artefact the benchmark writes
goes through these helpers -- never through ``json.dump`` directly.

One exception, and it is load-bearing: **checkpoints must not be quantised**.
Rounding a float to six decimals is exactly the right thing for a comparable
artefact and exactly the wrong thing for a value that will be fed back into the
simulator, because a resumed episode would then continue from a *slightly
different* world than the one it stopped in. Rounding a station rating in the
seventh decimal is enough to change the town growth it drives, and from there
every subsequent turn. So checkpoints use ``quantise=False``, which serialises
floats at Python's shortest round-tripping repr -- portable, and exact.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

#: Number of decimal places every float is quantised to before serialisation.
#: Chosen so that currency (integer pounds) and ratios (0..1) both survive, while
#: the low bits where platform float noise lives are discarded.
FLOAT_DECIMALS = 6


class NonFiniteFloatError(ValueError):
    """Raised when a value that cannot round-trip through JSON is serialised."""


def canonicalise(value: Any, *, quantise: bool = True) -> Any:
    """Recursively convert ``value`` into JSON-safe, deterministic primitives.

    With ``quantise=False`` floats are passed through unrounded, for checkpoints
    that have to reproduce a world exactly rather than merely comparably.
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise NonFiniteFloatError(f"cannot serialise non-finite float: {value!r}")
        rounded = round(value, FLOAT_DECIMALS) if quantise else value
        # Collapse -0.0 to 0.0 so sign-of-zero never changes the bytes.
        if rounded == 0:
            return 0.0
        # Integral floats keep the ".0" so the type stays visible in the bytes.
        return rounded
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return canonicalise(dataclasses.asdict(value), quantise=quantise)
    if isinstance(value, dict):
        return {
            str(k): canonicalise(v, quantise=quantise)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [canonicalise(v, quantise=quantise) for v in value]
    if isinstance(value, (set, frozenset)):
        # Sets have no inherent order; sort by canonical repr for stability.
        return [
            canonicalise(v, quantise=quantise)
            for v in sorted(value, key=lambda v: dumps(canonicalise(v)))
        ]
    if hasattr(value, "to_dict"):
        return canonicalise(value.to_dict(), quantise=quantise)
    raise TypeError(f"cannot canonicalise value of type {type(value).__name__}")


def dumps(value: Any, *, indent: int | None = None, quantise: bool = True) -> str:
    """Serialise ``value`` to canonical JSON text.

    ``quantise=False`` keeps full float precision; see the module docstring for
    why checkpoints -- and only checkpoints -- need it.
    """
    canonical = canonicalise(value, quantise=quantise)
    separators = (",", ":") if indent is None else (",", ": ")
    return json.dumps(
        canonical,
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False,
        indent=indent,
        separators=separators,
    )


def loads(text: str) -> Any:
    """Parse JSON text. Thin wrapper so call sites never import ``json``."""
    return json.loads(text)


def write_json(
    path: str | os.PathLike[str],
    value: Any,
    *,
    indent: int | None = 2,
    quantise: bool = True,
) -> Path:
    """Atomically write ``value`` as canonical JSON to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dumps(value, indent=indent, quantise=quantise)
    if indent is not None:
        payload += "\n"
    _atomic_write_text(target, payload)
    return target


def read_json(path: str | os.PathLike[str]) -> Any:
    """Read canonical JSON from ``path``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_text(path: str | os.PathLike[str], text: str) -> Path:
    """Atomically write UTF-8 text, normalising line endings to ``\\n``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(target, text.replace("\r\n", "\n"))
    return target


def append_jsonl(path: str | os.PathLike[str], value: Any) -> None:
    """Append one canonical-JSON record to a JSON Lines file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(dumps(value) + "\n")


def read_jsonl(path: str | os.PathLike[str]) -> list[Any]:
    """Read every record from a JSON Lines file, skipping blank lines."""
    target = Path(path)
    if not target.exists():
        return []
    records = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _atomic_write_text(target: Path, text: str) -> None:
    """Write via a temp file + rename so readers never observe a partial file.

    This is what makes an interrupted run resumable: any artefact that exists on
    disk is complete, so the resume logic can trust file presence.
    """
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
