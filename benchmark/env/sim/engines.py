"""The engine catalogue for the reference simulator.

Engines gate what an agent can do and when, which is what makes "technology
adoption speed" and "vehicle types used" measurable. The catalogue is a fixed
table rather than generated, so it is identical across seeds: two runs differ
because of the map and the model, never because of the vehicles on offer.

Each engine has an introduction year and a retirement year. Availability is a
pure function of the in-game year, so it is trivially deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..constants import VEHICLE_MODE


@dataclass(frozen=True)
class Engine:
    """One purchasable vehicle design."""

    engine_id: str
    name: str
    kind: str
    intro_year: int
    retire_year: int
    #: Units of cargo carried.
    capacity: int
    #: Cargo classes this engine can carry. ``"ANY_FREIGHT"`` expands to every
    #: non-town cargo; passenger and mail engines are explicit.
    cargo: tuple[str, ...]
    #: Top speed in km/h.
    speed: int
    #: Purchase price in pounds.
    cost: int
    #: Annual running cost in pounds.
    running_cost: int
    #: Reliability when new, 0..1. Decays with age.
    reliability: float

    @property
    def mode(self) -> str:
        return VEHICLE_MODE[self.kind]

    def available_in(self, year: int) -> bool:
        return self.intro_year <= year < self.retire_year

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "name": self.name,
            "kind": self.kind,
            "capacity": self.capacity,
            "cargo": list(self.cargo),
            "speed": self.speed,
            "cost": self.cost,
            "running_cost": self.running_cost,
            "reliability": round(self.reliability, 3),
            "intro_year": self.intro_year,
        }


_FREIGHT = ("COAL", "OIL", "LVST", "GOOD", "GRAIN", "WOOD", "IORE", "STEL", "VALU")
_PASS = ("PASS",)
_PASS_MAIL = ("PASS", "MAIL")
_MAIL = ("MAIL", "VALU")


def _e(*args: Any) -> Engine:
    return Engine(*args)


#: The catalogue, ordered by kind then introduction year.
ENGINES: tuple[Engine, ...] = (
    # -- trains: steam, then diesel, then electric-era speeds -------------
    _e("train_steam_light",  "Kirby Paul Tank",   "TRAIN", 1925, 1965,  60, _FREIGHT,  90,  45000,  4200, 0.72),
    _e("train_steam_pass",   "Chaney 'Jubilee'",  "TRAIN", 1930, 1970,  80, _PASS_MAIL, 112, 62000,  5100, 0.75),
    _e("train_diesel_early", "Ginzu A4",          "TRAIN", 1955, 1995, 110, _FREIGHT,  120, 88000,  6400, 0.83),
    _e("train_diesel_pass",  "SH '125'",          "TRAIN", 1960, 2000, 120, _PASS_MAIL, 160, 105000, 7200, 0.86),
    _e("train_heavy",        "Asiastar Freight",  "TRAIN", 1975, 2035, 190, _FREIGHT,  140, 148000, 9100, 0.90),
    _e("train_express",      "Millennium Z1",     "TRAIN", 1995, 2060, 180, _PASS_MAIL, 240, 210000, 11800, 0.93),
    # -- buses -------------------------------------------------------------
    _e("bus_early",          "MPS Regal Bus",     "BUS",   1925, 1960,  25, _PASS,      56,  9500,   1400, 0.74),
    _e("bus_mid",            "Hereford Leopard",  "BUS",   1955, 1990,  31, _PASS,      72,  13500,  1700, 0.84),
    _e("bus_modern",         "Foster Bus",        "BUS",   1985, 2060,  42, _PASS,      96,  21000,  2200, 0.91),
    # -- trucks ------------------------------------------------------------
    _e("truck_early",        "Balogh Van",        "TRUCK", 1925, 1960,  20, _FREIGHT,   56,  8800,   1300, 0.73),
    _e("truck_mail",         "MPS Mail Truck",    "TRUCK", 1925, 1975,  22, _MAIL,      64,  9200,   1350, 0.76),
    _e("truck_mid",          "Witcombe Lorry",    "TRUCK", 1958, 1995,  28, _FREIGHT,   80,  14200,  1750, 0.85),
    _e("truck_modern",       "Foster Hauler",     "TRUCK", 1988, 2060,  38, _FREIGHT,  104,  23500,  2400, 0.92),
    # -- aircraft ----------------------------------------------------------
    _e("air_prop",           "Sampson U52",       "AIRCRAFT", 1940, 1980,  40, _PASS_MAIL, 240, 78000,  9800, 0.70),
    _e("air_jet",            "Airtaxi A21",       "AIRCRAFT", 1965, 2010,  90, _PASS_MAIL, 480, 165000, 15200, 0.82),
    _e("air_widebody",       "Yate Aerospace RT", "AIRCRAFT", 1990, 2060, 190, _PASS_MAIL, 560, 310000, 22400, 0.89),
    # -- ships -------------------------------------------------------------
    _e("ship_freight_early", "Bakewell Coaster",  "SHIP",  1925, 1975, 180, _FREIGHT,   32,  56000,  4600, 0.78),
    _e("ship_ferry",         "Yate Ferry",        "SHIP",  1930, 1990, 140, _PASS_MAIL,  40,  48000,  4100, 0.80),
    _e("ship_bulk",          "Chugley Hauler",    "SHIP",  1970, 2060, 340, _FREIGHT,    48, 112000,  7300, 0.88),
)

ENGINES_BY_ID: dict[str, Engine] = {engine.engine_id: engine for engine in ENGINES}


def available_engines(year: int, kinds: tuple[str, ...] | None = None) -> list[Engine]:
    """Every engine purchasable in ``year``, optionally filtered by vehicle kind."""
    result = [engine for engine in ENGINES if engine.available_in(year)]
    if kinds is not None:
        allowed = set(kinds)
        result = [engine for engine in result if engine.kind in allowed]
    return result


def engine_generation(engine: Engine) -> int:
    """Ordinal generation of an engine within its kind, 0 for the oldest.

    Used by the technology-adoption metric: buying generation 2 the year it
    appears scores differently from still buying generation 0 in 1990.
    """
    same_kind = sorted(
        (candidate for candidate in ENGINES if candidate.kind == engine.kind),
        key=lambda candidate: (candidate.intro_year, candidate.engine_id),
    )
    return same_kind.index(engine)


def latest_generation(kind: str, year: int) -> int:
    """The best generation index available for ``kind`` in ``year``."""
    options = [engine for engine in ENGINES if engine.kind == kind and engine.available_in(year)]
    if not options:
        return 0
    return max(engine_generation(engine) for engine in options)
