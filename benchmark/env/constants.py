"""The wire vocabulary: the identifiers the observation schema, the action schema
and the OpenTTD adapter all name things by.

These are part of the protocol -- changing one is a ``PROTOCOL_VERSION`` bump,
because recorded episodes would no longer parse. They are *names*, not rules:
what a cargo pays, what a tile costs to build on and how long a route takes are
OpenTTD's to decide, and this module deliberately says nothing about any of it.
"""

from __future__ import annotations

#: Cargo identifiers: the OpenTTD temperate-climate set.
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

#: Transport modes. Each has its own network and station kinds.
TRANSPORT_MODES: tuple[str, ...] = ("RAIL", "ROAD", "AIR", "WATER")

#: Station kinds.
STATION_KINDS: tuple[str, ...] = ("RAIL", "BUS", "TRUCK", "AIRPORT", "DOCK")

#: Vehicle kinds an agent can purchase.
VEHICLE_KINDS: tuple[str, ...] = ("TRAIN", "BUS", "TRUCK", "AIRCRAFT", "SHIP")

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

#: Terrain classes a tile can be reported as. What each costs to build on is
#: OpenTTD's business; these are only the names the observation uses.
#:
#: ``BLOCKED`` is not a landform -- it means the tile is occupied and nothing can
#: be built on it. It takes priority over landform when both are true, because
#: "you cannot build here" is the fact that changes what an agent should do.
TERRAIN_CLASSES: tuple[str, ...] = (
    "WATER",
    "BLOCKED",
    "FLAT",
    "HILLY",
    "MOUNTAIN",
)
