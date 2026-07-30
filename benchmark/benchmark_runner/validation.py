"""Three-stage action validation.

Every proposed action passes through three gates, and a rejection at any gate is
*recorded with an explanation and handed back to the agent*, never silently
dropped:

1. **schema** -- is this a well-formed action of a known type?
2. **semantic** -- does it make sense against the current observation? (Does that
   station id exist? Is the tile on the map? Can that vehicle kind call there?)
3. **environment** -- does the world accept it? (Enough cash? Buildable tile?)

The middle stage is the interesting one. It exists because the environment can
only answer "no", whereas the observation is enough to explain *why* the answer
will be no, in the agent's own terms. It also means adding a new environment does
not mean re-implementing the explanations.

Stage two deliberately does not duplicate everything stage three checks. Where a
rule needs authoritative world state (terrain, exact catchment overlap), the
environment is the source of truth and stage two lets it through.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core import schema as schema_mod
from ..env.actions import ACTIONS, ActionRecord, validate_action
from ..env.base import ActionOutcome, Environment
from ..env.constants import VEHICLE_STATION_KINDS

#: Validation stage names, in order.
STAGES: tuple[str, ...] = ("schema", "semantic", "environment", "accepted")


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating and (if valid) executing one action."""

    record: ActionRecord

    @property
    def accepted(self) -> bool:
        return self.record.accepted


class ActionValidator:
    """Validates and executes a turn's actions against an environment."""

    def __init__(self, *, max_actions_per_turn: int = 40) -> None:
        self.max_actions_per_turn = max_actions_per_turn

    def execute_turn(
        self, environment: Environment, observation: dict[str, Any], actions: list[Any]
    ) -> list[ActionRecord]:
        """Validate and execute ``actions`` in order, returning one record each.

        The observation is re-read from the environment after each accepted
        mutating action so semantic checks see current state -- otherwise building
        a station and then referring to it in the same turn would be judged
        against a stale world.
        """
        records: list[ActionRecord] = []
        current = observation

        for index, action in enumerate(actions):
            if index >= self.max_actions_per_turn:
                records.append(
                    ActionRecord(
                        index=index,
                        action=action if isinstance(action, dict) else {"action": "<malformed>"},
                        stage="semantic",
                        accepted=False,
                        errors=(
                            f"turn action limit of {self.max_actions_per_turn} reached; "
                            "this action and any after it were not executed",
                        ),
                    )
                )
                continue

            schema_errors = validate_action(action)
            if schema_errors:
                records.append(
                    ActionRecord(
                        index=index,
                        action=action if isinstance(action, dict) else {"action": "<malformed>"},
                        stage="schema",
                        accepted=False,
                        errors=tuple(str(error) for error in schema_errors),
                    )
                )
                continue

            semantic_errors = self.check_semantics(action, current)
            if semantic_errors:
                records.append(
                    ActionRecord(
                        index=index,
                        action=action,
                        stage="semantic",
                        accepted=False,
                        errors=tuple(semantic_errors),
                    )
                )
                continue

            outcome = environment.apply(action)
            if not outcome.ok:
                records.append(
                    ActionRecord(
                        index=index,
                        action=action,
                        stage="environment",
                        accepted=False,
                        errors=(outcome.reason,),
                    )
                )
                continue

            records.append(
                ActionRecord(
                    index=index,
                    action=action,
                    stage="accepted",
                    accepted=True,
                    cost=outcome.cost,
                    created=dict(outcome.created),
                )
            )
            if ACTIONS[action["action"]].mutating:
                current = environment.observe()

        return records

    # -- stage two ---------------------------------------------------------

    def check_semantics(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        """Check one schema-valid action against the observation."""
        name = action["action"]
        checker = getattr(self, f"_check_{_snake(name)}", None)
        errors = self._check_common(action, observation)
        if checker is not None:
            errors.extend(checker(action, observation))
        return errors

    def _check_common(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        """Bounds-check every tile the action mentions."""
        width = int(observation.get("map", {}).get("width", 0))
        height = int(observation.get("map", {}).get("height", 0))
        errors: list[str] = []
        for key in ("tile", "from", "to"):
            tile = action.get(key)
            if not isinstance(tile, list) or len(tile) != 2:
                continue
            x, y = tile
            if not (0 <= x < width and 0 <= y < height):
                errors.append(
                    f"{key} tile [{x}, {y}] is outside the {width}x{height} map"
                )
        return errors

    # -- per-action semantic checks ----------------------------------------

    def _check_purchase_vehicle(
        self, action: dict[str, Any], observation: dict[str, Any]
    ) -> list[str]:
        errors: list[str] = []
        depots = {depot["depot_id"]: depot for depot in observation.get("depots", [])}
        depot = depots.get(action["depot_id"])
        if depot is None:
            errors.append(
                f"no depot with id {action['depot_id']}; existing depots: "
                f"{sorted(depots) or 'none'}"
            )

        engines = {engine["engine_id"]: engine for engine in observation.get("available_engines", [])}
        engine = engines.get(action["engine_id"])
        if engine is None:
            errors.append(
                f"engine {action['engine_id']!r} is not available this year; "
                f"available: {', '.join(sorted(engines)) or 'none'}"
            )
        elif depot is not None and engine["kind"] != depot["kind"]:
            errors.append(
                f"engine {engine['engine_id']!r} is a {engine['kind']} but depot "
                f"{depot['depot_id']} is a {depot['kind']} depot"
            )

        if engine is not None:
            errors.extend(self._check_orders(action.get("orders") or [], engine["kind"], observation))
            count = int(action.get("count", 1))
            total = engine["cost"] * count
            cash = int(observation.get("cash", 0))
            if total > cash:
                headroom = int(observation.get("max_loan", 0)) - int(observation.get("loan", 0))
                errors.append(
                    f"{count} x {engine['engine_id']} costs £{total:,} but only "
                    f"£{cash:,} is available (loan headroom £{headroom:,})"
                )
        return errors

    def _check_modify_orders(
        self, action: dict[str, Any], observation: dict[str, Any]
    ) -> list[str]:
        vehicles = {vehicle["vehicle_id"]: vehicle for vehicle in observation.get("vehicles", [])}
        vehicle = vehicles.get(action["vehicle_id"])
        if vehicle is None:
            return [
                f"no vehicle with id {action['vehicle_id']}; existing vehicles: "
                f"{sorted(vehicles) or 'none'}"
            ]
        return self._check_orders(action["orders"], vehicle["kind"], observation)

    def _check_orders(
        self, orders: list[dict[str, Any]], vehicle_kind: str, observation: dict[str, Any]
    ) -> list[str]:
        stations = {station["station_id"]: station for station in observation.get("stations", [])}
        allowed_kinds = VEHICLE_STATION_KINDS.get(vehicle_kind, ())
        errors: list[str] = []
        for position, order in enumerate(orders):
            station = stations.get(order["station_id"])
            if station is None:
                errors.append(
                    f"order {position} refers to station {order['station_id']}, which does not "
                    f"exist; existing stations: {sorted(stations) or 'none'}"
                )
                continue
            if station["kind"] not in allowed_kinds:
                errors.append(
                    f"order {position}: a {vehicle_kind} cannot call at station "
                    f"{station['station_id']} ({station['name']}, kind {station['kind']}); "
                    f"it needs one of {', '.join(allowed_kinds)}"
                )
        distinct = {order["station_id"] for order in orders}
        if orders and len(distinct) < 2:
            errors.append(
                "a route needs at least two distinct stations to earn revenue; "
                f"got {len(distinct)}"
            )
        return errors

    def _check_sell_vehicle(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        return self._require_vehicle(action["vehicle_id"], observation)

    def _check_send_vehicle_to_depot(
        self, action: dict[str, Any], observation: dict[str, Any]
    ) -> list[str]:
        return self._require_vehicle(action["vehicle_id"], observation)

    def _check_start_stop_vehicle(
        self, action: dict[str, Any], observation: dict[str, Any]
    ) -> list[str]:
        return self._require_vehicle(action["vehicle_id"], observation)

    def _check_rename_station(
        self, action: dict[str, Any], observation: dict[str, Any]
    ) -> list[str]:
        stations = {station["station_id"] for station in observation.get("stations", [])}
        if action["station_id"] not in stations:
            return [
                f"no station with id {action['station_id']}; existing stations: "
                f"{sorted(stations) or 'none'}"
            ]
        return []

    def _check_take_loan(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        headroom = int(observation.get("max_loan", 0)) - int(observation.get("loan", 0))
        if headroom <= 0:
            return [f"the loan is already at its maximum of £{observation.get('max_loan', 0):,}"]
        if action["amount"] > headroom:
            return [f"can only borrow £{headroom:,} more"]
        return []

    def _check_repay_loan(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        loan = int(observation.get("loan", 0))
        cash = int(observation.get("cash", 0))
        errors: list[str] = []
        if action["amount"] > loan:
            errors.append(f"the outstanding loan is only £{loan:,}")
        if action["amount"] > cash:
            errors.append(f"repaying £{action['amount']:,} needs more than the £{cash:,} in cash")
        return errors

    def _check_build_signal(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        # Whether a tile carries track is authoritative world state, not visible
        # in the observation, so this is left to the environment.
        return []

    def _check_build_bridge(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        return self._check_span(action)

    def _check_build_tunnel(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        return self._check_span(action)

    @staticmethod
    def _check_span(action: dict[str, Any]) -> list[str]:
        start, end = action["from"], action["to"]
        if start == end:
            return ["a bridge or tunnel needs two different endpoints"]
        if start[0] != end[0] and start[1] != end[1]:
            return [
                f"{start} and {end} must share a row or a column; "
                "bridges and tunnels cannot run diagonally"
            ]
        return []

    def _check_build_rail(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        return self._check_line(action)

    def _check_build_road(self, action: dict[str, Any], observation: dict[str, Any]) -> list[str]:
        return self._check_line(action)

    @staticmethod
    def _check_line(action: dict[str, Any]) -> list[str]:
        start, end = action["from"], action["to"]
        dx, dy = end[0] - start[0], end[1] - start[1]
        if dx != 0 and dy != 0 and abs(dx) != abs(dy):
            return [
                f"{start} and {end} are not aligned on a row, column or 45-degree diagonal; "
                "lay track as a sequence of straight segments"
            ]
        return []

    @staticmethod
    def _require_vehicle(vehicle_id: int, observation: dict[str, Any]) -> list[str]:
        ids = {vehicle["vehicle_id"] for vehicle in observation.get("vehicles", [])}
        if vehicle_id not in ids:
            return [f"no vehicle with id {vehicle_id}; existing vehicles: {sorted(ids) or 'none'}"]
        return []


def describe_record(record: ActionRecord) -> str:
    """One-line feedback string for a validated action, shown to the agent."""
    if record.accepted:
        created = ", ".join(f"{key}={value}" for key, value in sorted(record.created.items()))
        detail = f" ({created})" if created else ""
        cost = f" cost £{record.cost:,}" if record.cost else ""
        return f"{record.name} accepted{detail}{cost}."
    reason = "; ".join(record.errors) or "rejected"
    return f"{record.name} rejected at {record.stage} validation: {reason}"


def _snake(name: str) -> str:
    out: list[str] = []
    for index, character in enumerate(name):
        if character.isupper() and index:
            out.append("_")
        out.append(character.lower())
    return "".join(out)


__all__ = [
    "STAGES",
    "ActionValidator",
    "ValidationResult",
    "describe_record",
    "schema_mod",
    "ActionOutcome",
]
