"""Maintenance decision layer (F7) sharing B4 RUL thresholds."""

from __future__ import annotations

from typing import Any


def recommend_action(rul_low: float, critical: float = 20.0, warning: float = 50.0) -> str:
    """Return conservative maintenance action based on lower uncertainty bound `rul_low`."""
    if rul_low < critical:
        return "inspect now"
    if rul_low < warning:
        return f"plan within {max(1, int(round(rul_low)))} cycles"
    return "monitor"


def build_maintenance_plan(
    engines: list[dict[str, Any]],
    critical: float = 20.0,
    warning: float = 50.0,
) -> list[dict[str, Any]]:
    """Sort fleet entries by conservative `rul_low` (fallback `predicted_rul`) and attach actions."""
    plan = []
    for row in engines:
        effective = float(row["rul_low"]) if row.get("rul_low") is not None else float(row["predicted_rul"])
        item = dict(row)
        item["effective_rul"] = round(effective, 2)
        item["recommended_action"] = recommend_action(effective, critical=critical, warning=warning)
        plan.append(item)
    plan.sort(key=lambda r: (r["effective_rul"], r["predicted_rul"]))
    return plan
