"""Translating a scenario's world description into OpenTTD's generator settings.

A scenario says what kind of world it wants -- how big, how rough, how wet, how
many towns and industries. OpenTTD's map generator is configured through
``openttd.cfg`` before the server starts, and its settings are named and scaled
differently. This module is that translation and nothing else.

It exists because the alternative was worse than it looked. Before this, only
map *size*, start year and competitor count reached the game, and every other
parameter in every scenario file was silently discarded: a scenario asking for a
64x64 map with 14% water and 20 industries got OpenTTD's defaults -- 256x256,
whatever water the generator felt like, 4-density industry. Twenty-two scenarios
that read as twenty-two different worlds were, to the game, the same world at
different lengths. Nothing warned about it, because dropping an unknown key is
exactly what a permissive loader does.

What each knob actually does was measured against OpenTTD 14.1 rather than read
off the setting names, because two of them do not behave as their names suggest:

* ``custom_town_number`` **works**, up to what the map can hold. Asking for 4
  towns on 64x64 gives 4; asking for 12 or 40 gives 6, because OpenTTD will not
  pack towns closer than it will.
* ``custom_industry_number`` **does nothing** at any value, with the density enum
  set to custom or otherwise. The enum itself only distinguishes *none* from
  *some*: density 0 gives zero industries and 1 through 5 all give the same map.
  On a 64x64 temperate map that is about ten industries, roughly one per type.
  So industry count is a hint here, not a setting, and a scenario asking for 20
  or for 40 will get the same world.
* ``custom_sea_level`` **works** and is monotonic -- 6, 14 and 44 gave 36%, 42%
  and 67% water -- but it is OpenTTD's sea *level*, not a coverage fraction, so
  the number a scenario asks for is not the coverage it gets. Wetter is reliably
  wetter; exact coverage is the generator's business.

:func:`unsupported_params` names everything with no OpenTTD equivalent at all, so
a run records what it asked for and did not get instead of letting a scenario
file describe a world nobody is running.
"""

from __future__ import annotations

import math
from typing import Any

#: ``map_x``/``map_y`` are power-of-two exponents: 6 is 64 tiles, 12 is 4096.
MIN_MAP_EXPONENT = 6
MAX_MAP_EXPONENT = 12

#: Enum value meaning "use the matching ``custom_*`` number instead of a band".
TOWNS_CUSTOM = 4
SEA_LEVEL_CUSTOM = 4

#: ``difficulty.industry_density``. Only the zero case is distinguishable: every
#: non-zero band produced an identical map in testing.
INDUSTRY_NONE = 0
INDUSTRY_NORMAL = 3

#: ``difficulty.terrain_type``: very flat, flat, hilly, mountainous, alpinist.
#: The only one of these knobs with no exact-count escape hatch, so a scenario's
#: roughness lands in the nearest band.
TERRAIN_BANDS = 5

#: Scenario parameters the harness consumes itself rather than passing to the
#: generator.
HARNESS_PARAMS: frozenset[str] = frozenset(
    {"turns", "days_per_turn", "start_year", "competitors"}
)

#: ``difficulty.vehicle_breakdowns``: none, reduced, normal.
BREAKDOWN_BANDS = 3

#: ``difficulty.competitor_speed``: very slow through very fast.
COMPETITOR_SPEED_BANDS = 5

#: Scenario parameters OpenTTD has no equivalent for. Listed rather than dropped:
#: a scenario that sets one of these is asking for something it will not get, and
#: the run should say so out loud.
UNSUPPORTED_PARAMS: frozenset[str] = frozenset(
    {
        # OpenTTD derives a company's opening balance from its loan; there is no
        # separate starting-cash setting.
        "starting_cash",
        "starting_loan",
        # Town sizes come from the generator and then from growth; they cannot be
        # seeded to a target population.
        "base_population",
        # Industry lifecycle was the old simulator's to schedule. OpenTTD opens and
        # closes industries on its own terms and exposes no rate for it.
        "industry_closure_rate",
        "industry_opening_rate",
        "minimum_open_industries",
        # A starting network. OpenTTD has no way to seed one, and the adapter has
        # no build-out phase, so the five scenarios that ask for this currently
        # begin from an empty map like every other scenario.
        "prebuilt",
        "prebuild_routes",
        "prebuild_orphan_stations",
        # Competitor wealth and expansion rate belong to OpenTTD's AI, which has
        # its own difficulty model; only overall speed is settable.
        "competitor_expansion_rate",
        "competitor_start_value",
    }
)


def _exponent(size: Any, default: int = 8) -> int:
    """Nearest legal power-of-two exponent for a requested edge length."""
    try:
        tiles = int(size)
    except (TypeError, ValueError):
        return default
    if tiles <= 0:
        return default
    exponent = round(math.log2(tiles))
    return max(MIN_MAP_EXPONENT, min(MAX_MAP_EXPONENT, exponent))


def _band(fraction: Any, bands: int, default: float = 0.5) -> int:
    """Put a 0..1 fraction into one of ``bands`` evenly spaced buckets."""
    try:
        value = float(fraction)
    except (TypeError, ValueError):
        value = default
    value = max(0.0, min(1.0, value))
    return max(0, min(bands - 1, int(round(value * (bands - 1)))))


def map_exponents(params: dict[str, Any]) -> tuple[int, int]:
    """The ``map_x``/``map_y`` exponents a scenario asks for.

    ``openttd_map_size_x``/``_y`` win when present, so a scenario written against
    OpenTTD's own units can say so directly instead of round-tripping through
    tile counts.
    """
    if "openttd_map_size_x" in params or "openttd_map_size_y" in params:
        return (
            int(params.get("openttd_map_size_x", 8)),
            int(params.get("openttd_map_size_y", 8)),
        )
    return _exponent(params.get("map_width")), _exponent(params.get("map_height"))


def generator_settings(params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """OpenTTD config sections that make the generator build the asked-for world.

    Merged into ``openttd.cfg`` before the server starts, which is the only point
    at which they have any effect: changing them on a running game does not
    regenerate the map.
    """
    settings: dict[str, dict[str, Any]] = {"difficulty": {}, "game_creation": {}}

    if "town_count" in params:
        settings["difficulty"]["number_towns"] = TOWNS_CUSTOM
        settings["game_creation"]["custom_town_number"] = max(1, int(params["town_count"]))

    if "industry_count" in params:
        # Only "any" versus "none" survives; see the module docstring. Writing the
        # setting anyway keeps the world independent of the build's default, and
        # a scenario that genuinely wants an empty map gets one.
        count = float(params["industry_count"]) * float(params.get("industry_scale", 1.0))
        settings["difficulty"]["industry_density"] = (
            INDUSTRY_NONE if count < 1 else INDUSTRY_NORMAL
        )

    if "water_fraction" in params:
        # OpenTTD's sea level, not a coverage fraction: higher is reliably wetter,
        # but the coverage that results is the generator's to decide.
        percent = max(1, min(90, round(float(params["water_fraction"]) * 100)))
        settings["difficulty"]["quantity_sea_lakes"] = SEA_LEVEL_CUSTOM
        settings["game_creation"]["custom_sea_level"] = percent

    if "terrain_roughness" in params:
        settings["difficulty"]["terrain_type"] = _band(params["terrain_roughness"], TERRAIN_BANDS)

    if "max_loan" in params:
        settings["difficulty"]["max_loan"] = int(params["max_loan"])

    if "breakdown_multiplier" in params:
        # 1.0 is OpenTTD's normal rate; anything below halves it to "reduced".
        settings["difficulty"]["vehicle_breakdowns"] = _band(
            float(params["breakdown_multiplier"]) / 2.0, BREAKDOWN_BANDS
        )

    if "competitor_skill" in params:
        settings["difficulty"]["competitor_speed"] = _band(
            params["competitor_skill"], COMPETITOR_SPEED_BANDS
        )

    if "recessions" in params:
        # OpenTTD's ``difficulty.economy`` is the boom-and-bust switch. A scenario
        # cannot schedule downturns by year here, but it can ask for an economy
        # that has them at all, which is the part that changes the task.
        settings["difficulty"]["economy"] = bool(params["recessions"])

    return {section: values for section, values in settings.items() if values}


def unsupported_params(params: dict[str, Any]) -> list[str]:
    """Scenario parameters this scenario sets that OpenTTD will not honour.

    Returned so the caller can record them in the manifest and warn, rather than
    letting a scenario file describe a world nobody is running.
    """
    known = HARNESS_PARAMS | UNSUPPORTED_PARAMS | {
        "map_width", "map_height", "openttd_map_size_x", "openttd_map_size_y",
        "town_count", "industry_count", "industry_scale", "water_fraction",
        "terrain_roughness", "max_loan", "breakdown_multiplier", "competitor_skill",
        "recessions",
    }
    unsupported = [name for name in params if name in UNSUPPORTED_PARAMS]
    unsupported += [name for name in params if name not in known]
    return sorted(set(unsupported))
