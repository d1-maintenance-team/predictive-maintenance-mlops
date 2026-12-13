"""Maintenance decision layer (F7) sharing the unified §15.1 status rule."""

from __future__ import annotations

from typing import Any

from ml.common.health import classify


def recommend_action(predicted_rul: float, critical: float = 20.0, warning: float = 50.0) -> str:
    """Return maintenance action from primary `predicted_rul` vs unified thresholds."""
    if predicted_rul < critical:
        return "inspect now"
    if predicted_rul < warning:
        return f"plan within {max(1, int(round(predicted_rul)))} cycles"
    return "monitor"


def build_maintenance_plan(
    engines: list[dict[str, Any]],
    critical: float = 20.0,
    warning: float = 50.0,
) -> list[dict[str, Any]]:
    """Sort fleet entries by `predicted_rul` and attach unified status, uncertainty flag, and action."""
    plan = []
    for row in engines:
        pred = float(row["predicted_rul"])
        low = float(row["rul_low"]) if row.get("rul_low") is not None else None
        decision = classify(pred, low, critical=critical, warning=warning)
        item = dict(row)
        item["status"] = decision.status
        item["status_code"] = decision.status_code
        item["uncertainty_flag"] = decision.uncertainty_flag
        item["effective_rul"] = round(pred, 2)
        item["recommended_action"] = recommend_action(pred, critical=critical, warning=warning)
        plan.append(item)
    plan.sort(key=lambda r: (r["predicted_rul"], r.get("rul_low") if r.get("rul_low") is not None else r["predicted_rul"]))
    return plan
