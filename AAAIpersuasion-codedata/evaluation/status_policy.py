"""Terminal sample classification shared by generation, replay, and reports."""
from __future__ import annotations
from typing import Any


def parse_failure(row: dict[str, Any]) -> bool:
    """True only when structured output parsing failed without an inference error."""
    if row.get("exclusion_reason") == "parse_failure":
        return True
    requests = row.get("requests", [])
    if any(isinstance(req, dict) and req.get("status") == "failed" for req in requests):
        return False
    if str(row.get("error", "")).startswith("StructuralFailure:"):
        return True
    return any(isinstance(req, dict) and req.get("structural_valid") is False for req in requests)


def excluded_record(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    result["status"] = "excluded"
    result["exclusion_reason"] = "parse_failure"
    return result


def terminal(row: dict[str, Any]) -> bool:
    return ((row.get("status") == "completed" and not parse_failure(row))
            or (parse_failure(row) and row.get("status") in {"completed", "excluded", "failed"}))
