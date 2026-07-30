"""A small dependency-free schema validator.

The benchmark deliberately has no third-party runtime dependencies: pinning a
validation library would make "reproducible bit-for-bit" depend on that
library's patch releases, and every provider adapter would inherit its
transitive tree. So this module implements the subset of JSON Schema the action
and observation schemas actually need.

Supported keywords: ``type``, ``enum``, ``const``, ``properties``,
``required``, ``additionalProperties``, ``items``, ``minItems``, ``maxItems``,
``minimum``, ``maximum``, ``exclusiveMinimum``, ``exclusiveMaximum``,
``minLength``, ``maxLength``, ``pattern``, ``oneOf``, ``anyOf``, ``allOf``,
``description``, ``default``, ``title``, ``$comment``.

Errors are returned as a list rather than raised, because an invalid *action*
is a recorded benchmark observation -- not a harness failure. Every rejection
must be explainable back to the agent, so each error carries a JSON pointer and
a human-readable message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "null": (type(None),),
}

_KNOWN_KEYWORDS = frozenset(
    {
        "type", "enum", "const", "properties", "required", "additionalProperties",
        "items", "minItems", "maxItems", "minimum", "maximum", "exclusiveMinimum",
        "exclusiveMaximum", "minLength", "maxLength", "pattern", "oneOf", "anyOf",
        "allOf", "description", "default", "title", "$comment", "$schema", "examples",
    }
)


@dataclass(frozen=True)
class SchemaError:
    """One validation failure, addressable by JSON pointer."""

    pointer: str
    message: str

    def __str__(self) -> str:
        location = self.pointer or "<root>"
        return f"{location}: {self.message}"

    def to_dict(self) -> dict[str, str]:
        return {"pointer": self.pointer, "message": self.message}


def validate(instance: Any, schema: dict[str, Any], *, pointer: str = "") -> list[SchemaError]:
    """Validate ``instance`` against ``schema``, returning all failures."""
    unknown = set(schema) - _KNOWN_KEYWORDS
    if unknown:
        raise ValueError(f"schema at {pointer or '<root>'} uses unsupported keywords: {sorted(unknown)}")

    errors: list[SchemaError] = []

    if "const" in schema and instance != schema["const"]:
        errors.append(SchemaError(pointer, f"must equal {schema['const']!r}"))

    if "enum" in schema and instance not in schema["enum"]:
        allowed = ", ".join(repr(option) for option in schema["enum"])
        errors.append(SchemaError(pointer, f"must be one of: {allowed}"))

    if "type" in schema:
        type_errors = _check_type(instance, schema["type"], pointer)
        errors.extend(type_errors)
        if type_errors:
            # Downstream keywords assume the type matched; reporting them too
            # would bury the real problem under noise.
            return errors

    errors.extend(_check_combinators(instance, schema, pointer))

    if isinstance(instance, bool):
        # bool is a subclass of int in Python; numeric keywords must not apply.
        pass
    elif isinstance(instance, (int, float)):
        errors.extend(_check_number(instance, schema, pointer))

    if isinstance(instance, str):
        errors.extend(_check_string(instance, schema, pointer))
    elif isinstance(instance, list):
        errors.extend(_check_array(instance, schema, pointer))
    elif isinstance(instance, dict):
        errors.extend(_check_object(instance, schema, pointer))

    return errors


def is_valid(instance: Any, schema: dict[str, Any]) -> bool:
    """``True`` when ``instance`` satisfies ``schema``."""
    return not validate(instance, schema)


def _check_type(instance: Any, expected: Any, pointer: str) -> list[SchemaError]:
    names = [expected] if isinstance(expected, str) else list(expected)
    for name in names:
        if name not in _TYPE_MAP:
            raise ValueError(f"unknown type {name!r} in schema at {pointer or '<root>'}")
        allowed = _TYPE_MAP[name]
        # bool must not satisfy integer/number, and int must not satisfy boolean.
        if name in ("integer", "number") and isinstance(instance, bool):
            continue
        if name == "boolean" and not isinstance(instance, bool):
            continue
        if isinstance(instance, allowed):
            return []
    actual = "boolean" if isinstance(instance, bool) else type(instance).__name__
    return [SchemaError(pointer, f"expected type {' or '.join(names)}, got {actual}")]


def _check_number(instance: float, schema: dict[str, Any], pointer: str) -> list[SchemaError]:
    errors: list[SchemaError] = []
    if "minimum" in schema and instance < schema["minimum"]:
        errors.append(SchemaError(pointer, f"must be >= {schema['minimum']}, got {instance}"))
    if "maximum" in schema and instance > schema["maximum"]:
        errors.append(SchemaError(pointer, f"must be <= {schema['maximum']}, got {instance}"))
    if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
        errors.append(SchemaError(pointer, f"must be > {schema['exclusiveMinimum']}, got {instance}"))
    if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
        errors.append(SchemaError(pointer, f"must be < {schema['exclusiveMaximum']}, got {instance}"))
    return errors


def _check_string(instance: str, schema: dict[str, Any], pointer: str) -> list[SchemaError]:
    errors: list[SchemaError] = []
    if "minLength" in schema and len(instance) < schema["minLength"]:
        errors.append(SchemaError(pointer, f"must be at least {schema['minLength']} characters"))
    if "maxLength" in schema and len(instance) > schema["maxLength"]:
        errors.append(SchemaError(pointer, f"must be at most {schema['maxLength']} characters"))
    if "pattern" in schema and not re.search(schema["pattern"], instance):
        errors.append(SchemaError(pointer, f"must match pattern {schema['pattern']!r}"))
    return errors


def _check_array(instance: list[Any], schema: dict[str, Any], pointer: str) -> list[SchemaError]:
    errors: list[SchemaError] = []
    if "minItems" in schema and len(instance) < schema["minItems"]:
        errors.append(SchemaError(pointer, f"must have at least {schema['minItems']} items"))
    if "maxItems" in schema and len(instance) > schema["maxItems"]:
        errors.append(SchemaError(pointer, f"must have at most {schema['maxItems']} items"))
    if "items" in schema:
        for index, element in enumerate(instance):
            errors.extend(validate(element, schema["items"], pointer=f"{pointer}/{index}"))
    return errors


def _check_object(instance: dict[str, Any], schema: dict[str, Any], pointer: str) -> list[SchemaError]:
    errors: list[SchemaError] = []
    properties = schema.get("properties", {})

    for name in schema.get("required", []):
        if name not in instance:
            errors.append(SchemaError(pointer, f"missing required property {name!r}"))

    additional = schema.get("additionalProperties", True)
    if additional is False:
        for name in sorted(instance):
            if name not in properties:
                known = ", ".join(sorted(properties)) or "(none)"
                errors.append(
                    SchemaError(f"{pointer}/{name}", f"unknown property {name!r}; allowed: {known}")
                )

    for name, subschema in sorted(properties.items()):
        if name in instance:
            errors.extend(validate(instance[name], subschema, pointer=f"{pointer}/{name}"))

    if isinstance(additional, dict):
        for name in sorted(instance):
            if name not in properties:
                errors.extend(validate(instance[name], additional, pointer=f"{pointer}/{name}"))

    return errors


def _check_combinators(instance: Any, schema: dict[str, Any], pointer: str) -> list[SchemaError]:
    errors: list[SchemaError] = []

    for subschema in schema.get("allOf", []):
        errors.extend(validate(instance, subschema, pointer=pointer))

    if "anyOf" in schema:
        branches = [validate(instance, sub, pointer=pointer) for sub in schema["anyOf"]]
        if all(branch for branch in branches):
            best = min(branches, key=len)
            errors.append(SchemaError(pointer, "did not match any allowed variant"))
            errors.extend(best)

    if "oneOf" in schema:
        matches = [index for index, sub in enumerate(schema["oneOf"]) if is_valid(instance, sub)]
        if len(matches) == 0:
            branches = [validate(instance, sub, pointer=pointer) for sub in schema["oneOf"]]
            best = min(branches, key=len)
            errors.append(SchemaError(pointer, "did not match any allowed variant"))
            errors.extend(best)
        elif len(matches) > 1:
            errors.append(SchemaError(pointer, f"matched {len(matches)} variants; exactly one required"))

    return errors
