from __future__ import annotations

import json
from typing import Any


class ValidationResult:
    def __init__(self, valid: bool, parsed: Any = None, error: str | None = None):
        self.valid = valid
        self.parsed = parsed
        self.error = error


def parse_json_output(answer: str) -> ValidationResult:
    text = answer.strip()
    if not text:
        return ValidationResult(False, error="empty response")
    try:
        return ValidationResult(True, parsed=json.loads(text))
    except json.JSONDecodeError as exc:
        return ValidationResult(False, error=f"invalid JSON: {exc.msg}")


def validate_against_schema(parsed: Any, schema: Any) -> ValidationResult:
    if schema is None:
        return ValidationResult(True, parsed=parsed)

    if hasattr(schema, "model_validate"):
        try:
            result = schema.model_validate(parsed)
            return ValidationResult(True, parsed=result)
        except Exception as exc:
            return ValidationResult(False, error=f"schema validation failed: {exc}")

    if isinstance(schema, dict) and ("required" in schema or "properties" in schema or "type" in schema):
        errors = _validate_json_schema(parsed, schema)
        if errors:
            return ValidationResult(False, error="; ".join(errors))
        return ValidationResult(True, parsed=parsed)

    if isinstance(schema, type):
        if isinstance(parsed, schema):
            return ValidationResult(True, parsed=parsed)
        return ValidationResult(False, error=f"expected {schema.__name__}")

    return ValidationResult(parsed == schema, parsed=parsed)


def _validate_json_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    errors: list[str] = []
    expected = schema.get("type")
    type_map = {
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "null": type(None),
    }
    if expected:
        allowed = type_map.get(expected)
        if allowed is not None:
            if expected in ("integer", "number") and isinstance(value, bool):
                matches = False
            elif expected == "integer":
                matches = isinstance(value, int) and not isinstance(value, bool)
            else:
                matches = isinstance(value, allowed)
            if not matches:
                errors.append(f"{path}: expected {expected}")

    if isinstance(value, dict):
        for required in schema.get("required", []):
            if required not in value:
                errors.append(f"{path}: missing required field {required}")
        properties = schema.get("properties", {})
        for key, child_schema in properties.items():
            if key in value:
                errors.extend(_validate_json_schema(value[key], child_schema, f"{path}.{key}"))

    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            errors.extend(_validate_json_schema(item, schema["items"], f"{path}[{index}]"))
    return errors


def validate_structured_output(answer: str, schema: Any = None) -> ValidationResult:
    parsed = parse_json_output(answer)
    if not parsed.valid:
        return parsed
    if schema is None:
        return parsed
    return validate_against_schema(parsed.parsed, schema)
