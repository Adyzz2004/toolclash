"""Check the arguments of a tool call against the tool's JSON schema.

Picking the right tool is half the job: a call with a missing required field, a
number where a string belongs, or a value outside the allowed list fails just the
same. This checks the top level of the arguments (what models get wrong most
often) without pulling in a full JSON-schema library: required fields, types,
enum values, and unknown fields when the schema forbids extra ones.
"""

from __future__ import annotations

from typing import Any

_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def argument_problems(arguments: dict[str, Any] | str | None, schema: dict[str, Any]) -> list[str]:
    """Short descriptions of what is wrong with ``arguments``; empty when they are fine."""
    if arguments is None:
        return []
    if not isinstance(arguments, dict):
        return ["arguments are not a JSON object"]
    problems = []
    properties = schema.get("properties") or {}
    for name in schema.get("required") or []:
        if name not in arguments:
            problems.append(f"missing required '{name}'")
    for name, value in arguments.items():
        spec = properties.get(name)
        if spec is None:
            if schema.get("additionalProperties") is False:
                problems.append(f"unknown argument '{name}'")
            continue
        if not isinstance(spec, dict):
            continue
        expected = spec.get("type")
        if expected and not _has_type(value, expected):
            problems.append(f"'{name}' should be {_type_text(expected)}, got {type(value).__name__}")
        elif "enum" in spec and value not in spec["enum"]:
            problems.append(f"'{name}' must be one of {spec['enum']}, got {value!r}")
    return problems


def _has_type(value: Any, expected: str | list[str]) -> bool:
    names = expected if isinstance(expected, list) else [expected]
    for name in names:
        if name == "null" and value is None:
            return True
        types = _TYPES.get(name)
        if types is None:
            return True  # a type we do not check
        if isinstance(value, bool) and name in ("integer", "number"):
            continue  # True is an int in Python, but not in JSON
        if isinstance(value, types):
            return True
    return False


def _type_text(expected: str | list[str]) -> str:
    return " or ".join(expected) if isinstance(expected, list) else expected
