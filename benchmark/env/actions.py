"""The action vocabulary and its schemas.

Everything an agent can do is an explicit, typed, discriminated record. There is
no natural-language fallback and no heuristic interpretation layer: if a model
wants to build a station it emits ``{"action": "BuildStation", ...}`` with every
required field. That constraint is what makes runs replayable -- the recorded
``parsed_actions.json`` is a complete, executable description of the episode.

Adding an action means adding one entry to :data:`ACTIONS`. The schema, the
prompt's action reference, the validator and the docs all read from that entry,
so there is exactly one place to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core import schema as schema_mod
from .constants import (
    CARGO_TYPES,
    DIRECTIONS,
    ORDER_FLAGS,
    SIGNAL_TYPES,
    STATION_KINDS,
    TERRAFORM_DIRECTIONS,
    VEHICLE_KINDS,
)

# --------------------------------------------------------------------------
# Reusable schema fragments
# --------------------------------------------------------------------------

TILE_SCHEMA: dict[str, Any] = {
    "type": "array",
    "description": "Map tile as [x, y], zero-indexed from the north-west corner.",
    "items": {"type": "integer", "minimum": 0},
    "minItems": 2,
    "maxItems": 2,
}

_ID = {"type": "integer", "minimum": 0}
_MONEY = {"type": "integer", "minimum": 1}

ORDER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "One stop in a vehicle's repeating schedule.",
    "additionalProperties": False,
    "required": ["station_id"],
    "properties": {
        "station_id": dict(_ID, description="Station to call at."),
        "flags": {
            "type": "array",
            "description": "Loading behaviour at this stop. Defaults to LOAD_ANY.",
            "items": {"type": "string", "enum": list(ORDER_FLAGS)},
            "maxItems": 3,
        },
    },
}


@dataclass(frozen=True)
class ActionSpec:
    """Definition of one action type."""

    name: str
    category: str
    summary: str
    properties: dict[str, Any]
    required: tuple[str, ...] = ()
    #: True when the action mutates the world and so must be counted as a
    #: decision. ``SkipTurn`` is the only non-mutating action.
    mutating: bool = True

    @property
    def schema(self) -> dict[str, Any]:
        """Full JSON schema for this action, including the discriminator."""
        properties = {"action": {"const": self.name, "type": "string"}}
        properties.update(self.properties)
        return {
            "type": "object",
            "title": self.name,
            "description": self.summary,
            "additionalProperties": False,
            "required": ["action", *self.required],
            "properties": properties,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "summary": self.summary,
            "schema": self.schema,
        }


def _spec(
    name: str,
    category: str,
    summary: str,
    properties: dict[str, Any],
    required: tuple[str, ...] = (),
    *,
    mutating: bool = True,
) -> ActionSpec:
    return ActionSpec(name, category, summary, properties, required, mutating=mutating)


# --------------------------------------------------------------------------
# The action set
# --------------------------------------------------------------------------

ACTIONS: dict[str, ActionSpec] = {
    spec.name: spec
    for spec in [
        _spec(
            "BuildRail",
            "infrastructure",
            "Lay rail track along the straight line between two tiles. Both tiles "
            "must share a row, a column or a 45-degree diagonal, and both endpoints "
            "must be clear land -- a station or depot is entered from the track tile "
            "beside it, so lay track up to its neighbour rather than onto it.",
            {
                "from": TILE_SCHEMA,
                "to": TILE_SCHEMA,
                "direction": {
                    "type": "string",
                    "enum": list(DIRECTIONS),
                    "description": "Optional hint recorded for replay; does not affect the build.",
                },
            },
            ("from", "to"),
        ),
        _spec(
            "BuildRoad",
            "infrastructure",
            "Lay road along the straight line between two tiles. The two tiles must "
            "share an x or a y: diagonals are refused. Both endpoints must be clear "
            "land -- a station or depot is entered from the road tile beside it, so "
            "lay road up to its neighbour rather than onto it.",
            {"from": TILE_SCHEMA, "to": TILE_SCHEMA},
            ("from", "to"),
        ),
        _spec(
            "ConnectRoad",
            "infrastructure",
            "Connect two tiles by road, letting OpenTTD's own pathfinder choose the "
            "route. It goes around obstacles and bridges or tunnels where it must, "
            "so unlike BuildRoad the tiles between need not be clear or in a "
            "straight line. Prefer this for joining two places; use BuildRoad only "
            "for a specific short segment. Reports how many tiles, bridges and "
            "tunnels it built and what they cost.",
            {"from": TILE_SCHEMA, "to": TILE_SCHEMA},
            ("from", "to"),
        ),
        _spec(
            "BuildStation",
            "infrastructure",
            "Build a station. Its catchment area collects cargo from nearby towns "
            "and industries.",
            {
                "tile": TILE_SCHEMA,
                "kind": {"type": "string", "enum": list(STATION_KINDS)},
                "name": {"type": "string", "minLength": 1, "maxLength": 64},
                "platforms": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                    "description": "Rail stations only: number of platforms. Defaults to 1.",
                },
                "length": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                    "description": "Rail stations only: platform length in tiles. Defaults to 3.",
                },
            },
            ("tile", "kind"),
        ),
        _spec(
            "BuildDepot",
            "infrastructure",
            "Build a depot, where vehicles of the matching mode are bought and serviced.",
            {
                "tile": TILE_SCHEMA,
                "kind": {"type": "string", "enum": list(VEHICLE_KINDS)},
            },
            ("tile", "kind"),
        ),
        _spec(
            "BuildBridge",
            "infrastructure",
            "Bridge the gap between two tiles, crossing water or lower ground.",
            {
                "from": TILE_SCHEMA,
                "to": TILE_SCHEMA,
                "mode": {"type": "string", "enum": ["RAIL", "ROAD"]},
            },
            ("from", "to", "mode"),
        ),
        _spec(
            "BuildTunnel",
            "infrastructure",
            "Drive a tunnel between two tiles through higher ground.",
            {
                "from": TILE_SCHEMA,
                "to": TILE_SCHEMA,
                "mode": {"type": "string", "enum": ["RAIL", "ROAD"]},
            },
            ("from", "to", "mode"),
        ),
        _spec(
            "BuildAirport",
            "infrastructure",
            "Build an airport. Shorthand for BuildStation with kind AIRPORT, plus a "
            "size class that sets capacity and cost.",
            {
                "tile": TILE_SCHEMA,
                "size": {"type": "string", "enum": ["SMALL", "LARGE", "INTERNATIONAL"]},
                "name": {"type": "string", "minLength": 1, "maxLength": 64},
            },
            ("tile",),
        ),
        _spec(
            "BuildDock",
            "infrastructure",
            "Build a dock on a coastal tile. Shorthand for BuildStation with kind DOCK.",
            {
                "tile": TILE_SCHEMA,
                "name": {"type": "string", "minLength": 1, "maxLength": 64},
            },
            ("tile",),
        ),
        _spec(
            "BuildSignal",
            "infrastructure",
            "Place a signal on an existing rail tile to allow more trains to share track.",
            {
                "tile": TILE_SCHEMA,
                "type": {"type": "string", "enum": list(SIGNAL_TYPES)},
            },
            ("tile",),
        ),
        _spec(
            "Terraform",
            "infrastructure",
            "Raise, lower or level terrain over a rectangular area.",
            {
                "from": TILE_SCHEMA,
                "to": TILE_SCHEMA,
                "direction": {"type": "string", "enum": list(TERRAFORM_DIRECTIONS)},
            },
            ("from", "to", "direction"),
        ),
        _spec(
            "Demolish",
            "infrastructure",
            "Clear owned infrastructure from a rectangular area. Refunds nothing.",
            {"from": TILE_SCHEMA, "to": TILE_SCHEMA},
            ("from", "to"),
        ),
        _spec(
            "PurchaseVehicle",
            "fleet",
            "Buy a vehicle from a depot and give it a route. The engine must be "
            "available in the current year and match the depot's mode.",
            {
                # A tile, not an id. It used to be `depot_id`, an integer that was
                # really OpenTTD's tile index -- so it looked like `station_id`,
                # which is a small counter, and models guessed at it: across five
                # runs, half of every refusal was "there is no depot with id 0",
                # or an id one higher than a depot that did exist. A depot is a
                # place, and every other action names a place as [x, y].
                "depot_tile": TILE_SCHEMA,
                # An OpenTTD engine id is an integer. It was a string when the ids
            # came from a simulator's catalogue, and the mismatch rejected every
            # purchase the agent ever attempted.
            "engine_id": {"type": "integer", "minimum": 0},
                "orders": {
                    "type": "array",
                    "description": "Repeating schedule; needs at least two distinct stops to earn.",
                    "items": ORDER_SCHEMA,
                    "maxItems": 24,
                },
                "name": {"type": "string", "minLength": 1, "maxLength": 64},
                "count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Buy this many identical vehicles. Defaults to 1.",
                },
                "cargo": {
                    "type": "string",
                    "enum": list(CARGO_TYPES),
                    "description": (
                        "Refit the vehicle to carry this cargo. Most engines carry "
                        "only what they were built for, so usually the right move "
                        "is to pick an engine whose own cargo is the one you want."
                    ),
                },
            },
            ("depot_tile", "engine_id"),
        ),
        _spec(
            "SellVehicle",
            "fleet",
            "Sell a vehicle for its depreciated value. It must be stopped in a depot.",
            {"vehicle_id": _ID},
            ("vehicle_id",),
        ),
        _spec(
            "ModifyOrders",
            "fleet",
            "Replace a vehicle's schedule wholesale.",
            {
                "vehicle_id": _ID,
                "orders": {"type": "array", "items": ORDER_SCHEMA, "maxItems": 24},
            },
            ("vehicle_id", "orders"),
        ),
        _spec(
            "SendVehicleToDepot",
            "fleet",
            "Order a vehicle to the nearest depot for servicing, which restores reliability.",
            {"vehicle_id": _ID},
            ("vehicle_id",),
        ),
        _spec(
            "StartStopVehicle",
            "fleet",
            "Start or stop a vehicle. Stopped vehicles earn nothing but still cost.",
            {"vehicle_id": _ID, "running": {"type": "boolean"}},
            ("vehicle_id", "running"),
        ),
        _spec(
            "RenameStation",
            "admin",
            "Rename a station. Has no economic effect; recorded for naming-consistency analysis.",
            {"station_id": _ID, "name": {"type": "string", "minLength": 1, "maxLength": 64}},
            ("station_id", "name"),
        ),
        _spec(
            "TakeLoan",
            "finance",
            "Draw down more of the available loan facility, up to the maximum.",
            {"amount": dict(_MONEY, description="Pounds to borrow.")},
            ("amount",),
        ),
        _spec(
            "RepayLoan",
            "finance",
            "Repay part of the outstanding loan from cash, reducing interest.",
            {"amount": dict(_MONEY, description="Pounds to repay.")},
            ("amount",),
        ),
        _spec(
            "SkipTurn",
            "control",
            "Do nothing this turn. The only action that does not change the world; "
            "use it deliberately rather than emitting an empty action list.",
            {
                "reason": {
                    "type": "string",
                    "maxLength": 240,
                    "description": "Why waiting is the right move. Recorded, never scored.",
                }
            },
            mutating=False,
        ),
    ]
}

ACTION_NAMES: tuple[str, ...] = tuple(ACTIONS)

#: Actions grouped by category, for the prompt's action reference.
ACTIONS_BY_CATEGORY: dict[str, list[str]] = {}
for _spec_obj in ACTIONS.values():
    ACTIONS_BY_CATEGORY.setdefault(_spec_obj.category, []).append(_spec_obj.name)


# --------------------------------------------------------------------------
# The response envelope
# --------------------------------------------------------------------------

#: Schema for the whole JSON object a model must return each turn.
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["actions"],
    "properties": {
        "thoughts": {
            "type": "string",
            "maxLength": 20000,
            "description": "Free-text reasoning. Recorded, never parsed for actions.",
        },
        "plan": {
            "type": "object",
            "description": "The agent's current plan. Drives planning-horizon metrics.",
            "additionalProperties": False,
            "properties": {
                "horizon_turns": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 1000,
                    "description": "How many turns ahead this plan is intended to hold.",
                },
                "goals": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "maxLength": 240},
                    "maxItems": 20,
                    "description": "Named objectives, stable across turns while pursued.",
                },
            },
        },
        "notes": {
            "type": "string",
            "maxLength": 20000,
            "description": "Text carried into the next turn when memory is stateful.",
        },
        "actions": {
            "type": "array",
            "description": "Actions to execute in order this turn.",
            "items": {"type": "object"},
            "maxItems": 200,
        },
    },
}


def action_schema(name: str) -> dict[str, Any]:
    """Return the schema for one action name."""
    try:
        return ACTIONS[name].schema
    except KeyError:
        raise KeyError(f"unknown action {name!r}") from None


def validate_action(action: Any) -> list[schema_mod.SchemaError]:
    """Schema-validate one action, dispatching on its ``action`` discriminator.

    Dispatching manually rather than using ``oneOf`` across all specs keeps the
    error messages actionable: an agent that misspells one field of ``BuildRail``
    is told which field of ``BuildRail`` is wrong, not that its object failed to
    match any of twenty variants.
    """
    if not isinstance(action, dict):
        return [
            schema_mod.SchemaError("", f"action must be an object, got {type(action).__name__}")
        ]

    name = action.get("action")
    if name is None:
        return [schema_mod.SchemaError("/action", "missing required property 'action'")]
    if not isinstance(name, str):
        return [schema_mod.SchemaError("/action", "'action' must be a string")]
    if name not in ACTIONS:
        suggestion = _closest_action_name(name)
        message = f"unknown action {name!r}"
        if suggestion:
            message += f"; did you mean {suggestion!r}?"
        return [schema_mod.SchemaError("/action", message)]

    return [
        _explain_vocabulary(error, action)
        for error in schema_mod.validate(action, ACTIONS[name].schema)
    ]


#: Vehicle and station vocabulary mapped onto transport modes.
#:
#: The action set carries two overlapping vocabularies: a depot is specified by
#: *vehicle kind* (``kind: BUS``) while a bridge is specified by *transport mode*
#: (``mode: ROAD``). An agent that has just built a bus depot naturally writes
#: ``mode: BUS`` for the bridge that serves it. That is a trap in this schema
#: rather than a failure of reasoning, so the rejection names the right value
#: instead of only listing the legal ones.
_KIND_TO_MODE: dict[str, str] = {
    "BUS": "ROAD",
    "TRUCK": "ROAD",
    "TRAIN": "RAIL",
    "SHIP": "WATER",
    "AIRCRAFT": "AIR",
    "AIRPORT": "AIR",
    "DOCK": "WATER",
}

#: The reverse, for actions that want a vehicle kind and were given a mode.
_MODE_TO_KINDS: dict[str, str] = {
    "ROAD": "BUS or TRUCK",
    "RAIL": "TRAIN",
    "WATER": "SHIP",
    "AIR": "AIRCRAFT",
}


def _explain_vocabulary(
    error: schema_mod.SchemaError, action: dict[str, Any]
) -> schema_mod.SchemaError:
    """Add the missing half of a mode/kind mix-up to an enum rejection."""
    field = error.pointer.lstrip("/")
    if field not in ("mode", "kind") or "must be one of" not in error.message:
        return error

    supplied = action.get(field)
    if not isinstance(supplied, str):
        return error
    supplied = supplied.upper()

    hint = ""
    if field == "mode" and supplied in _KIND_TO_MODE:
        hint = f"; {supplied} is a vehicle or station kind — the mode you want is {_KIND_TO_MODE[supplied]}"
    elif field == "kind" and supplied in _MODE_TO_KINDS:
        hint = f"; {supplied} is a transport mode — the kind you want is {_MODE_TO_KINDS[supplied]}"
    if not hint:
        return error
    return schema_mod.SchemaError(error.pointer, error.message + hint)


def _closest_action_name(name: str) -> str | None:
    """Best-effort suggestion for a misspelled action name."""
    import difflib

    matches = difflib.get_close_matches(name, ACTION_NAMES, n=1, cutoff=0.6)
    return matches[0] if matches else None


def action_reference() -> list[dict[str, Any]]:
    """Machine-readable reference for every action, embedded in the prompt."""
    return [ACTIONS[name].to_dict() for name in ACTION_NAMES]


@dataclass(frozen=True)
class ActionRecord:
    """One action as recorded: what was proposed, and what became of it."""

    index: int
    action: dict[str, Any]
    stage: str  # "schema" | "semantic" | "environment" | "accepted"
    accepted: bool
    errors: tuple[str, ...] = ()
    cost: int = 0
    created: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action,
            "stage": self.stage,
            "accepted": self.accepted,
            "errors": list(self.errors),
            "cost": self.cost,
            "created": self.created,
        }

    @property
    def name(self) -> str:
        value = self.action.get("action")
        return value if isinstance(value, str) else "<malformed>"
