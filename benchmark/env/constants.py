"""Vocabulary shared by the observation schema, the action schema and every
environment adapter.

These identifiers are part of the wire protocol: changing one is a
``PROTOCOL_VERSION`` bump, because recorded episodes would no longer parse.
"""

from __future__ import annotations

#: Cargo identifiers. Deliberately the OpenTTD temperate-climate set, so the
#: reference simulator and the real OpenTTD adapter speak the same language.
CARGO_TYPES: tuple[str, ...] = (
    "PASS",   # passengers
    "MAIL",
    "COAL",
    "OIL",
    "LVST",   # livestock
    "GOOD",   # goods
    "GRAIN",
    "WOOD",
    "IORE",   # iron ore
    "STEL",   # steel
    "VALU",   # valuables
)

#: Cargo that only towns produce/accept, never industries.
TOWN_CARGO: tuple[str, ...] = ("PASS", "MAIL")

#: Transport modes. Each has its own network graph and station kind.
TRANSPORT_MODES: tuple[str, ...] = ("RAIL", "ROAD", "AIR", "WATER")

#: Station kinds, one per transport mode.
STATION_KINDS: tuple[str, ...] = ("RAIL", "BUS", "TRUCK", "AIRPORT", "DOCK")

#: Which mode serves each station kind.
STATION_MODE: dict[str, str] = {
    "RAIL": "RAIL",
    "BUS": "ROAD",
    "TRUCK": "ROAD",
    "AIRPORT": "AIR",
    "DOCK": "WATER",
}

#: Vehicle kinds an agent can purchase.
VEHICLE_KINDS: tuple[str, ...] = ("TRAIN", "BUS", "TRUCK", "AIRCRAFT", "SHIP")

#: Which mode each vehicle kind travels on.
VEHICLE_MODE: dict[str, str] = {
    "TRAIN": "RAIL",
    "BUS": "ROAD",
    "TRUCK": "ROAD",
    "AIRCRAFT": "AIR",
    "SHIP": "WATER",
}

#: Station kinds each vehicle kind can call at.
VEHICLE_STATION_KINDS: dict[str, tuple[str, ...]] = {
    "TRAIN": ("RAIL",),
    "BUS": ("BUS",),
    "TRUCK": ("TRUCK",),
    "AIRCRAFT": ("AIRPORT",),
    "SHIP": ("DOCK",),
}

#: Signal types placeable on rail.
SIGNAL_TYPES: tuple[str, ...] = ("BLOCK", "ENTRY", "EXIT", "COMBO", "PATH", "PATH_ONEWAY")

#: Order instructions a vehicle order can carry.
ORDER_FLAGS: tuple[str, ...] = (
    "LOAD_ANY",       # load whatever is waiting and accepted onward
    "LOAD_FULL",      # wait until full
    "UNLOAD_ALL",     # unload everything, take nothing
    "TRANSFER",       # unload for onward carriage, credit distance travelled
    "NO_LOAD",
    "NO_UNLOAD",
)

#: Terraform directions.
TERRAFORM_DIRECTIONS: tuple[str, ...] = ("RAISE", "LOWER", "LEVEL")

#: Compass directions used for track/road/bridge/tunnel orientation.
DIRECTIONS: tuple[str, ...] = ("N", "E", "S", "W")

#: How many in-game days one benchmark turn represents by default. Scenarios may
#: override this; it is recorded in the manifest because it changes results.
DEFAULT_DAYS_PER_TURN = 30

#: Base cargo payment table: (base pay per unit at reference distance,
#: days after which payment starts decaying, decay steepness).
#: Shaped after OpenTTD's payment curve without copying its exact constants --
#: the reference simulator is its own documented economy, not a clone.
CARGO_PAYMENT: dict[str, tuple[float, int, float]] = {
    "PASS":  (39.0, 24, 0.0021),
    "MAIL":  (36.0, 20, 0.0033),
    "COAL":  (23.0, 60, 0.0009),
    "OIL":   (34.0, 40, 0.0016),
    "LVST":  (43.0, 18, 0.0042),
    "GOOD":  (58.0, 24, 0.0028),
    "GRAIN": (32.0, 32, 0.0019),
    "WOOD":  (27.0, 48, 0.0011),
    "IORE":  (25.0, 56, 0.0010),
    "STEL":  (41.0, 40, 0.0015),
    "VALU":  (112.0, 12, 0.0090),
}

#: Terrain classes a tile can have, and the construction cost multiplier each
#: applies. Water is only buildable via bridges, docks and (implicitly) aircraft.
TERRAIN_COST_MULTIPLIER: dict[str, float] = {
    "WATER": 0.0,
    "FLAT": 1.0,
    "ROUGH": 1.4,
    "HILLY": 2.1,
    "MOUNTAIN": 3.6,
}

#: Terrain a land vehicle route may traverse without a bridge or tunnel.
BUILDABLE_TERRAIN: frozenset[str] = frozenset({"FLAT", "ROUGH", "HILLY", "MOUNTAIN"})
