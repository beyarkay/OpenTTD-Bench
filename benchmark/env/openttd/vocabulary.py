"""Translating OpenTTD's vocabulary into the benchmark's.

Kept in Python rather than in the Squirrel bridge on purpose: this is the part
most likely to need changing when a base set or a climate changes, and it is far
easier to test here than inside a running game.

The mapping is deliberately explicit. Guessing -- for instance assuming a cargo
label is already a benchmark identifier because most of them are -- would silently
mislabel exactly the cases that differ.
"""

from __future__ import annotations

from typing import Any

from ..constants import CARGO_TYPES

#: OpenTTD cargo label -> benchmark cargo identifier. The temperate set matches
#: almost one-for-one, which is why the two that differ are easy to miss:
#: OpenTTD pads labels to four characters (``OIL_``) and truncates longer names
#: (``GRAI``).
CARGO_LABEL_TO_ID: dict[str, str] = {
    "PASS": "PASS",
    "MAIL": "MAIL",
    "COAL": "COAL",
    "OIL_": "OIL",
    "LVST": "LVST",
    "GOOD": "GOOD",
    "GRAI": "GRAIN",
    "WOOD": "WOOD",
    "IORE": "IORE",
    "STEL": "STEL",
    "VALU": "VALU",
}

#: ``ScriptVehicle::VehicleType`` values, in declaration order.
VEHICLE_TYPE_TO_MODE: dict[int, str] = {0: "RAIL", 1: "ROAD", 2: "WATER", 3: "AIR"}

#: Mode -> the benchmark's vehicle kind. Road covers two kinds, so the cargo
#: decides: a passenger road vehicle is a bus, anything else is a truck.
MODE_TO_VEHICLE_KIND: dict[str, str] = {
    "RAIL": "TRAIN",
    "ROAD": "TRUCK",
    "WATER": "SHIP",
    "AIR": "AIRCRAFT",
}

#: The bridge's one-character terrain codes.
#:
#: ``BLOCKED`` is the load-bearing one and is checked before landform: it means
#: something is already on the tile -- a house, a tree, a road, another company's
#: work -- so nothing can be built there until it is cleared. It used to be folded
#: into ``ROUGH``, which reads as "buildable, just pricier", and agents planned
#: routes straight through towns.
#: There is no ROUGH. It existed only as the old name for "not buildable", so
#: once that became BLOCKED nothing could ever produce it -- measured on a real
#: 64x64 map, zero tiles. OpenTTD grades land by slope, not by roughness.
TERRAIN_CODE_TO_NAME: dict[str, str] = {
    "W": "WATER",
    "X": "BLOCKED",
    "F": "FLAT",
    "H": "HILLY",
    "M": "MOUNTAIN",
}


def cargo_id(label: str) -> str:
    """Benchmark cargo identifier for an OpenTTD label.

    Unknown cargo (a NewGRF set, or a non-temperate climate) keeps its label
    rather than being dropped: the agent can still reason about a cargo it has a
    name for, and silently discarding it would make the observation a lie.
    """
    cleaned = str(label).strip()
    return CARGO_LABEL_TO_ID.get(cleaned, cleaned.rstrip("_"))


def cargo_map(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Translate a ``{label: value}`` map into benchmark cargo identifiers."""
    return {cargo_id(label): value for label, value in (raw or {}).items()}


def vehicle_kind(vehicle_type: int, cargo: str) -> str:
    """The benchmark vehicle kind for an OpenTTD vehicle type and its cargo."""
    mode = VEHICLE_TYPE_TO_MODE.get(int(vehicle_type), "ROAD")
    if mode == "ROAD" and cargo_id(cargo) in ("PASS", "MAIL"):
        return "BUS"
    return MODE_TO_VEHICLE_KIND[mode]


def vehicle_kind_for_mode(mode: str, cargo: str) -> str:
    """Benchmark vehicle kind for a transport mode and the cargo carried.

    Road covers two kinds, so the cargo decides: a passenger or mail road vehicle
    is a bus, anything else a truck.
    """
    if mode == "ROAD":
        return "BUS" if cargo_id(cargo) in ("PASS", "MAIL") else "TRUCK"
    return MODE_TO_VEHICLE_KIND.get(mode, "TRUCK")


#: The reverse map, for actions travelling the other way. Built from the forward
#: one so the two cannot drift apart.
CARGO_ID_TO_LABEL: dict[str, str] = {
    identifier: label for label, identifier in CARGO_LABEL_TO_ID.items()
}


def cargo_label(identifier: str) -> str:
    """The OpenTTD label for a benchmark cargo identifier.

    Actions carry the benchmark's names, and the bridge only knows OpenTTD's, so
    an action naming GRAIN was refused with "no cargo called 'GRAIN'" -- correct,
    and useless, because GRAI is the same cargo under the name the game happens
    to use. Translation belongs on this seam, like every other name.
    """
    cleaned = str(identifier).strip()
    return CARGO_ID_TO_LABEL.get(cleaned, cleaned)


def unknown_cargo_labels(labels: list[str]) -> list[str]:
    """Labels this build reported that the benchmark has no identifier for.

    Reported in the manifest rather than ignored, because an episode played with
    cargo the metrics do not understand is not comparable with one that was not.
    """
    known = set(CARGO_TYPES)
    return sorted({label for label in labels if cargo_id(label) not in known})
