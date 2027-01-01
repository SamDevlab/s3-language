"""Stable structured report serialization."""

from __future__ import annotations

import hashlib
import json
import platform
from typing import Any

from . import MODEL_VERSION, __version__


def build_report(
    *,
    compiler_sha: str,
    model_properties: list[dict[str, Any]],
    solver: dict[str, Any],
    conformance: dict[str, Any] | None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema": "s3-formal-report/v1",
        "formal_lab_version": __version__,
        "model_version": MODEL_VERSION,
        "compiler_sha": compiler_sha,
        "environment": {"python": platform.python_version(), "implementation": platform.python_implementation()},
        "solver": solver,
        "model_properties": model_properties,
        "conformance": conformance or {"status": "NOT_REQUESTED", "properties": []},
        "summary": {},
    }
    all_properties = model_properties + list(report["conformance"].get("properties", []))
    statuses: dict[str, int] = {}
    for item in all_properties:
        statuses[item["status"]] = statuses.get(item["status"], 0) + 1
    report["summary"] = {
        "properties_total": len(all_properties),
        "property_status_counts": dict(sorted(statuses.items())),
        "finite_cases_checked": sum(item.get("checked_cases", 0) for item in all_properties),
        "model_cases_checked": sum(item["checked_cases"] for item in model_properties),
        "conformance_cases_checked": sum(item.get("checked_cases", 0) for item in report["conformance"].get("properties", [])),
        "solver_status": solver["status"],
    }
    canonical = json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["report_sha256"] = hashlib.sha256(canonical).hexdigest()
    return report


def serialize_report(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
