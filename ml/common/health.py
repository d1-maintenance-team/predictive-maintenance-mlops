"""Single source of truth for engine health classification (§15.1).

Status rule (unified across FastAPI, consumer, InfluxDB, Grafana, and frontend):
- ``predicted_rul < critical`` (20) -> ``CRITICAL`` (code 2)
- ``predicted_rul < warning``  (50) -> ``WARNING``  (code 1)
- ``predicted_rul >= warning``      -> ``NORMAL``   (code 0)

``rul_low`` and ``rul_high`` are kept as the ensemble uncertainty band.
When ``rul_low`` crosses a stricter threshold than ``predicted_rul``,
``uncertainty_flag`` is set to ``"à surveiller (incertitude)"`` without
contradicting the primary ``status``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

StatusLiteral = Literal["NORMAL", "WARNING", "CRITICAL"]

_THRESHOLDS_PATH = Path(__file__).resolve().parents[2] / "config" / "thresholds.json"


def load_thresholds() -> dict[str, float | int | str]:
    """Load shared thresholds from config/thresholds.json (with optional env override)."""
    raw = json.loads(_THRESHOLDS_PATH.read_text(encoding="utf-8"))
    crit = float(os.getenv("RUL_CRITICAL", os.getenv("RUL_CRITICAL_THRESHOLD", str(raw["critical"]))))
    warn = float(os.getenv("RUL_WARNING", os.getenv("RUL_WARNING_THRESHOLD", str(raw["warning"]))))
    return {
        "critical": crit,
        "warning": warn,
        "rul_cap": int(raw.get("rul_cap", 130)),
        "status_field": str(raw.get("status_field", "predicted_rul")),
    }


@dataclass(frozen=True)
class HealthDecision:
    status: StatusLiteral
    status_code: int
    uncertainty_flag: str


def _tier(val: float, critical: float, warning: float) -> tuple[StatusLiteral, int]:
    if val < critical:
        return "CRITICAL", 2
    if val < warning:
        return "WARNING", 1
    return "NORMAL", 0


def classify(
    predicted_rul: float,
    rul_low: float | None = None,
    *,
    critical: float | None = None,
    warning: float | None = None,
) -> HealthDecision:
    """Classify engine health strictly from ``predicted_rul`` plus optional uncertainty flag."""
    if critical is None or warning is None:
        cfg = load_thresholds()
        if critical is None:
            critical = float(cfg["critical"])
        if warning is None:
            warning = float(cfg["warning"])

    status, code = _tier(float(predicted_rul), float(critical), float(warning))
    flag = ""
    if rul_low is not None:
        _, low_code = _tier(float(rul_low), float(critical), float(warning))
        if low_code > code:
            flag = "à surveiller (incertitude)"
    return HealthDecision(status=status, status_code=code, uncertainty_flag=flag)
