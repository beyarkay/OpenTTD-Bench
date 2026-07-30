"""Deterministic world generation for the reference simulator.

Given a seed and a scenario's terrain/settlement parameters, this module
produces a map, a set of towns and a set of industries. Generation draws from
*labelled* RNG sub-streams (``rng.split("terrain")``, ``rng.split("towns")``,
...) so that changing the number of industries a scenario asks for cannot shift
the terrain, and adding a future generation step cannot perturb existing ones.
That property is what lets scenarios be added without invalidating recorded
episodes for other scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from ...core.rng import DeterministicRNG
from ..constants import CARGO_TYPES, TERRAIN_COST_MULTIPLIER

#: Terrain codes, stored as single characters so a whole map is one compact
#: string per row in snapshots.
TERRAIN_CODES: dict[str, str] = {
    "W": "WATER",
    "F": "FLAT",
    "R": "ROUGH",
    "H": "HILLY",
    "M": "MOUNTAIN",
}
TERRAIN_TO_CODE: dict[str, str] = {name: code for code, name in TERRAIN_CODES.items()}

#: Industry archetypes: what each produces per month and what it accepts.
#: ``base_production`` is scaled by the scenario's economy multiplier.
INDUSTRY_TYPES: dict[str, dict[str, Any]] = {
    "COAL_MINE":      {"produces": {"COAL": 90},  "accepts": (),               "needs_flat": False},
    "IRON_MINE":      {"produces": {"IORE": 80},  "accepts": (),               "needs_flat": False},
    "OIL_RIG":        {"produces": {"OIL": 110},  "accepts": (),               "needs_water": True},
    "OIL_WELLS":      {"produces": {"OIL": 95},   "accepts": (),               "needs_flat": True},
    "FOREST":         {"produces": {"WOOD": 85},  "accepts": (),               "needs_flat": False},
    "FARM":           {"produces": {"GRAIN": 70, "LVST": 45}, "accepts": (),   "needs_flat": True},
    "POWER_STATION":  {"produces": {},            "accepts": ("COAL",),        "needs_flat": True},
    "STEEL_MILL":     {"produces": {"STEL": 60},  "accepts": ("IORE",),        "needs_flat": True},
    "FACTORY":        {"produces": {"GOOD": 55},  "accepts": ("STEL", "GRAIN", "LVST"), "needs_flat": True},
    "SAWMILL":        {"produces": {"GOOD": 50},  "accepts": ("WOOD",),        "needs_flat": True},
    "REFINERY":       {"produces": {"GOOD": 58},  "accepts": ("OIL",),         "needs_flat": True},
    "BANK":           {"produces": {"VALU": 18},  "accepts": ("VALU",),        "needs_town": True},
}

_TOWN_NAME_STEMS = (
    "Bruns", "Frink", "Kinns", "Ludd", "Nettle", "Pen", "Quarr", "Rends", "Slop", "Tarn",
    "Un", "Verd", "Wend", "Yarr", "Ald", "Brack", "Corn", "Drum", "Ellis", "Fen",
    "Garth", "Hals", "Ink", "Jarrow", "Kell", "Lorn", "Mere", "Norr", "Ostle", "Pike",
)
_TOWN_NAME_TAILS = (
    "bury", "ford", "ton", "ham", "wick", "field", "bridge", "mouth", "dale", "worth",
    "stead", "combe", "thorpe", "by", "gate", "well", "shire", "port", "cross", "moor",
)


@dataclass
class Town:
    town_id: int
    name: str
    x: int
    y: int
    population: int
    #: Fractional growth carried between turns so growth is smooth and integral.
    growth_credit: float = 0.0
    #: Cargo delivered to this town since the episode began, by cargo type.
    delivered: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "town_id": self.town_id,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "population": self.population,
            "growth_credit": self.growth_credit,
            "delivered": dict(self.delivered),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Town":
        return cls(
            town_id=data["town_id"],
            name=data["name"],
            x=data["x"],
            y=data["y"],
            population=data["population"],
            growth_credit=data.get("growth_credit", 0.0),
            delivered=dict(data.get("delivered", {})),
        )


@dataclass
class Industry:
    industry_id: int
    name: str
    type: str
    x: int
    y: int
    #: Monthly production rate per cargo, after scenario scaling.
    production: dict[str, int]
    accepts: tuple[str, ...]
    open: bool = True
    #: Turn at which the industry closed, or ``None`` while open.
    closed_turn: int | None = None
    #: Multiplier on production, moved by the economy cycle and by deliveries.
    output_factor: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "industry_id": self.industry_id,
            "name": self.name,
            "type": self.type,
            "x": self.x,
            "y": self.y,
            "production": dict(self.production),
            "accepts": list(self.accepts),
            "open": self.open,
            "closed_turn": self.closed_turn,
            "output_factor": self.output_factor,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Industry":
        return cls(
            industry_id=data["industry_id"],
            name=data["name"],
            type=data["type"],
            x=data["x"],
            y=data["y"],
            production=dict(data["production"]),
            accepts=tuple(data["accepts"]),
            open=data["open"],
            closed_turn=data.get("closed_turn"),
            output_factor=data.get("output_factor", 1.0),
        )


@dataclass
class WorldMap:
    """The terrain grid. Immutable apart from terraforming."""

    width: int
    height: int
    #: One string per row, characters from :data:`TERRAIN_CODES`.
    rows: list[str]

    def terrain_at(self, x: int, y: int) -> str:
        if not self.in_bounds(x, y):
            return "WATER"
        return TERRAIN_CODES[self.rows[y][x]]

    def set_terrain(self, x: int, y: int, terrain: str) -> None:
        if not self.in_bounds(x, y):
            raise IndexError(f"tile ({x}, {y}) is outside the {self.width}x{self.height} map")
        code = TERRAIN_TO_CODE[terrain]
        row = self.rows[y]
        self.rows[y] = row[:x] + code + row[x + 1 :]

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_land(self, x: int, y: int) -> bool:
        return self.terrain_at(x, y) != "WATER"

    def cost_multiplier(self, x: int, y: int) -> float:
        return TERRAIN_COST_MULTIPLIER[self.terrain_at(x, y)]

    def is_coastal(self, x: int, y: int) -> bool:
        """Land adjacent to water: the only place a dock can go."""
        if not self.is_land(x, y):
            return False
        return any(not self.is_land(nx, ny) for nx, ny in neighbours(x, y))

    def to_dict(self) -> dict[str, Any]:
        return {"width": self.width, "height": self.height, "rows": list(self.rows)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorldMap":
        return cls(width=data["width"], height=data["height"], rows=list(data["rows"]))


def neighbours(x: int, y: int) -> Iterable[tuple[int, int]]:
    """The four orthogonally adjacent tiles."""
    yield x + 1, y
    yield x - 1, y
    yield x, y + 1
    yield x, y - 1


@dataclass
class GeneratedWorld:
    world_map: WorldMap
    towns: list[Town]
    industries: list[Industry]


def generate_world(rng: DeterministicRNG, params: dict[str, Any]) -> GeneratedWorld:
    """Build a complete world from ``params``.

    Recognised parameters (all with defaults, so scenarios only state what they
    care about): ``map_width``, ``map_height``, ``water_fraction``,
    ``terrain_roughness``, ``town_count``, ``industry_count``,
    ``industry_scale``, ``base_population``.
    """
    width = int(params.get("map_width", 64))
    height = int(params.get("map_height", 64))

    world_map = _generate_terrain(
        rng.split("terrain"),
        width,
        height,
        water_fraction=float(params.get("water_fraction", 0.14)),
        roughness=float(params.get("terrain_roughness", 0.35)),
    )
    towns = _place_towns(
        rng.split("towns"),
        world_map,
        count=int(params.get("town_count", 12)),
        base_population=int(params.get("base_population", 900)),
    )
    industries = _place_industries(
        rng.split("industries"),
        world_map,
        towns,
        count=int(params.get("industry_count", 20)),
        scale=float(params.get("industry_scale", 1.0)),
    )
    return GeneratedWorld(world_map=world_map, towns=towns, industries=industries)


def _generate_terrain(
    rng: DeterministicRNG, width: int, height: int, *, water_fraction: float, roughness: float
) -> WorldMap:
    """Value-noise heightmap, thresholded into terrain classes.

    A coarse lattice of random heights is bilinearly interpolated up to tile
    resolution, which produces contiguous mountain ranges and coastlines rather
    than per-tile salt-and-pepper noise. ``roughness`` controls how much
    fine-grained detail is layered on top.
    """
    lattice_step = max(4, min(width, height) // 8)
    lattice_w = width // lattice_step + 2
    lattice_h = height // lattice_step + 2
    coarse = [[rng.random() for _ in range(lattice_w)] for _ in range(lattice_h)]
    fine = [[rng.random() for _ in range(width)] for _ in range(height)]

    heights: list[list[float]] = []
    for y in range(height):
        row: list[float] = []
        gy, fy = divmod(y, lattice_step)
        ty = fy / lattice_step
        for x in range(width):
            gx, fx = divmod(x, lattice_step)
            tx = fx / lattice_step
            top = coarse[gy][gx] * (1 - tx) + coarse[gy][gx + 1] * tx
            bottom = coarse[gy + 1][gx] * (1 - tx) + coarse[gy + 1][gx + 1] * tx
            base = top * (1 - ty) + bottom * ty
            row.append(base * (1.0 - roughness) + fine[y][x] * roughness)
        heights.append(row)

    # Thresholds come from the height distribution itself, so the requested water
    # fraction is hit exactly regardless of what the noise happened to produce.
    flat_heights = sorted(value for row in heights for value in row)
    total = len(flat_heights)

    def quantile(fraction: float) -> float:
        index = min(total - 1, max(0, int(fraction * total)))
        return flat_heights[index]

    water_line = quantile(water_fraction)
    # The remaining land is split into flat / rough / hilly / mountain.
    land_span = 1.0 - water_fraction
    flat_line = quantile(water_fraction + land_span * 0.46)
    rough_line = quantile(water_fraction + land_span * 0.74)
    hilly_line = quantile(water_fraction + land_span * 0.92)

    rows: list[str] = []
    for y in range(height):
        characters: list[str] = []
        for x in range(width):
            value = heights[y][x]
            if value <= water_line:
                characters.append("W")
            elif value <= flat_line:
                characters.append("F")
            elif value <= rough_line:
                characters.append("R")
            elif value <= hilly_line:
                characters.append("H")
            else:
                characters.append("M")
        rows.append("".join(characters))
    return WorldMap(width=width, height=height, rows=rows)


def _place_towns(
    rng: DeterministicRNG, world_map: WorldMap, *, count: int, base_population: int
) -> list[Town]:
    """Scatter towns on land, keeping them apart via Poisson-disc rejection."""
    minimum_spacing = max(3, int(min(world_map.width, world_map.height) / (count**0.5 + 1)))
    placed: list[Town] = []
    used_names: set[str] = set()

    attempts = 0
    max_attempts = count * 400
    while len(placed) < count and attempts < max_attempts:
        attempts += 1
        x = rng.randint(1, world_map.width - 2)
        y = rng.randint(1, world_map.height - 2)
        if world_map.terrain_at(x, y) not in ("FLAT", "ROUGH"):
            continue
        if any(_chebyshev(x, y, town.x, town.y) < minimum_spacing for town in placed):
            continue
        name = _unique_town_name(rng, used_names)
        # Populations are lognormal-ish: a few large towns, many small ones.
        scale = 0.45 + rng.random() ** 2 * 2.4
        placed.append(
            Town(
                town_id=len(placed),
                name=name,
                x=x,
                y=y,
                population=max(120, int(base_population * scale)),
            )
        )

    # If spacing was too tight to fit them all, relax it rather than returning
    # fewer towns than the scenario documents.
    while len(placed) < count and minimum_spacing > 1:
        minimum_spacing -= 1
        for _ in range(count * 200):
            if len(placed) >= count:
                break
            x = rng.randint(1, world_map.width - 2)
            y = rng.randint(1, world_map.height - 2)
            if world_map.terrain_at(x, y) not in ("FLAT", "ROUGH"):
                continue
            if any(_chebyshev(x, y, town.x, town.y) < minimum_spacing for town in placed):
                continue
            placed.append(
                Town(
                    town_id=len(placed),
                    name=_unique_town_name(rng, used_names),
                    x=x,
                    y=y,
                    population=max(120, int(base_population * (0.45 + rng.random() ** 2 * 2.4))),
                )
            )
    return placed


def _place_industries(
    rng: DeterministicRNG,
    world_map: WorldMap,
    towns: list[Town],
    *,
    count: int,
    scale: float,
) -> list[Industry]:
    """Place industries, respecting each archetype's siting requirements.

    Primary producers and the secondary industries that consume them are placed
    in a fixed ratio, so a map always contains at least one viable production
    chain -- otherwise a low-industry scenario could be unwinnable by accident
    rather than by design.
    """
    names = sorted(INDUSTRY_TYPES)
    primary = [name for name in names if INDUSTRY_TYPES[name]["produces"] and not INDUSTRY_TYPES[name]["accepts"]]
    secondary = [name for name in names if INDUSTRY_TYPES[name]["accepts"]]

    plan: list[str] = []
    for index in range(count):
        # Two primaries for every secondary keeps supply ahead of demand.
        pool = primary if index % 3 != 2 else secondary
        plan.append(rng.choice(pool))

    industries: list[Industry] = []
    counters: dict[str, int] = {}
    for type_name in plan:
        spec = INDUSTRY_TYPES[type_name]
        tile = _find_industry_tile(rng, world_map, towns, spec, industries)
        if tile is None:
            continue
        x, y = tile
        counters[type_name] = counters.get(type_name, 0) + 1
        production = {
            cargo: max(1, int(rate * scale * rng.uniform(0.75, 1.3)))
            for cargo, rate in spec["produces"].items()
        }
        industries.append(
            Industry(
                industry_id=len(industries),
                name=f"{_pretty(type_name)} #{counters[type_name]}",
                type=type_name,
                x=x,
                y=y,
                production=production,
                accepts=tuple(spec["accepts"]),
            )
        )
    return industries


def _find_industry_tile(
    rng: DeterministicRNG,
    world_map: WorldMap,
    towns: list[Town],
    spec: dict[str, Any],
    existing: list[Industry],
) -> tuple[int, int] | None:
    """Find a legal tile for an industry archetype, or ``None`` if the map is full."""
    for _ in range(600):
        if spec.get("needs_town") and towns:
            town = rng.choice(towns)
            x = _clamp(town.x + rng.randint(-3, 3), 1, world_map.width - 2)
            y = _clamp(town.y + rng.randint(-3, 3), 1, world_map.height - 2)
        else:
            x = rng.randint(1, world_map.width - 2)
            y = rng.randint(1, world_map.height - 2)

        terrain = world_map.terrain_at(x, y)
        if spec.get("needs_water"):
            # Oil rigs sit on water, but must be reachable from a coast.
            if terrain != "WATER" or not any(world_map.is_land(nx, ny) for nx, ny in neighbours(x, y)):
                continue
        elif spec.get("needs_flat"):
            if terrain != "FLAT":
                continue
        elif terrain == "WATER":
            continue

        if any(_chebyshev(x, y, other.x, other.y) < 2 for other in existing):
            continue
        return x, y
    return None


def _unique_town_name(rng: DeterministicRNG, used: set[str]) -> str:
    for _ in range(500):
        name = rng.choice(_TOWN_NAME_STEMS) + rng.choice(_TOWN_NAME_TAILS)
        if name not in used:
            used.add(name)
            return name
    # Exhausting 600 combinations is only possible on absurd town counts; fall
    # back to a numbered name rather than looping forever.
    name = f"Town {len(used) + 1}"
    used.add(name)
    return name


def _pretty(type_name: str) -> str:
    return type_name.replace("_", " ").title()


def _chebyshev(ax: int, ay: int, bx: int, by: int) -> int:
    return max(abs(ax - bx), abs(ay - by))


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def cargo_is_known(cargo: str) -> bool:
    return cargo in CARGO_TYPES
