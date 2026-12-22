"""Tiny JSON Schema (draft 2020-12 subset) validator and LLM gate parser - stdlib only.

Supports: type, enum, const, required, properties, additionalProperties, items,
minimum, maximum, exclusiveMinimum, minLength, maxLength, minItems, maxItems,
uniqueItems. Enough to enforce the kit's schemas without third-party packages.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate(instance: Any, schema: Dict, path: str = "$") -> List[str]:
    errors: List[str] = []
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_TYPES[x](instance) for x in types):
            return [f"{path}: expected type {t}, got {type(instance).__name__}"]
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in enum")
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: must equal {schema['const']!r}")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: below minimum")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: above maximum")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: must be > {schema['exclusiveMinimum']}")
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: shorter than minLength")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: longer than maxLength")
    if isinstance(instance, dict):
        for r in schema.get("required", []):
            if r not in instance:
                errors.append(f"{path}: missing required property {r!r}")
        props = schema.get("properties", {})
        for k, v in instance.items():
            if k in props:
                errors.extend(validate(v, props[k], f"{path}.{k}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: additional property {k!r} not allowed")
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: fewer than minItems")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: more than maxItems")
        if schema.get("uniqueItems"):
            seen = [json.dumps(x, sort_keys=True) for x in instance]
            if len(set(seen)) != len(seen):
                errors.append(f"{path}: items not unique")
        if "items" in schema:
            for i, v in enumerate(instance):
                errors.extend(validate(v, schema["items"], f"{path}[{i}]"))
    return errors


def parse_llm_gate(raw: str, schema: Dict) -> Dict:
    """Parse an LLM response as a gate decision. Any failure fails CLOSED (VETO)."""
    closed = {"action": "VETO", "confidence": 0.0, "regime": "UNKNOWN",
              "invalidation_price": None, "reason_codes": ["INSUFFICIENT_INFORMATION"],
              "risk_flags": [], "gate_error": None}
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        closed["gate_error"] = "INVALID_JSON"
        return closed
    errs = validate(obj, schema)
    if errs:
        closed["gate_error"] = "SCHEMA_VIOLATION: " + "; ".join(errs[:3])
        return closed
    obj = dict(obj)
    obj["gate_error"] = None
    return obj


def gate_allows_entry(decision: Dict, min_confidence: float = 0.6) -> bool:
    """The gate can only ALLOW or block. It never creates a trade by itself."""
    if decision.get("gate_error"):
        return False
    if decision.get("action") != "ALLOW":
        return False
    if decision.get("confidence", 0) < min_confidence:
        return False
    if decision.get("regime") in ("RISK_OFF", "EVENT_RISK"):
        return False
    if "PROMPT_INJECTION_SUSPECTED" in decision.get("risk_flags", []):
        return False
    return True
