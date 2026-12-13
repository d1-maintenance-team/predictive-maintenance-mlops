"""Unit tests verifying A1 Node-RED per-sensor bounds (1x training range margin)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from infrastructure.nodered.compute_bounds import compute_bounds
from ml.common.cmapss import load_cmapss
from ml.common.labels import USEFUL_SENSORS
from simulator.replay_mqtt import make_sensor_offsets

ROOT = Path(__file__).resolve().parents[1]


def _extract_flow_bounds() -> dict[str, list[float]]:
    flows = json.loads((ROOT / "infrastructure" / "nodered" / "flows.json").read_text(encoding="utf-8"))
    validate_node = next(n for n in flows if n.get("id") == "fd001-validate")
    match = re.search(r"const BOUNDS = (\{[^;]+\});", validate_node["func"])
    assert match, "BOUNDS constant not found in fd001-validate Node-RED function"
    # Convert JS object keys to JSON strings
    js_obj = re.sub(r"\b(s\d+)\s*:", r'"\1":', match.group(1))
    return json.loads(js_obj)


def _count_rejected(df, bounds: dict[str, list[float]], offsets: dict[str, float] | None = None) -> int:
    offsets = offsets or {}
    rejected_mask = None
    for s in USEFUL_SENSORS:
        lo, hi = bounds[s]
        vals = df[s] + offsets.get(s, 0.0)
        bad = (vals < lo) | (vals > hi)
        rejected_mask = bad if rejected_mask is None else (rejected_mask | bad)
    return int(rejected_mask.sum())


def test_nodered_bounds_match_compute_bounds_1x_range() -> None:
    expected = compute_bounds(ROOT / "data" / "train_FD001.txt", margin=1.0)
    actual = _extract_flow_bounds()
    assert actual == expected


def test_nodered_bounds_pass_clean_and_drift_and_reject_corrupt() -> None:
    bounds = _extract_flow_bounds()
    train_df = load_cmapss(ROOT / "data" / "train_FD001.txt")
    test_df = load_cmapss(ROOT / "data" / "test_FD001.txt")

    # 0% rejected on clean test rows
    assert _count_rejected(test_df, bounds) == 0

    # 0% rejected after --drift transform at +2.5 sigma and +4.0 sigma
    for sigma in (2.5, 4.0):
        offsets = make_sensor_offsets(train_df, drift_sigma=sigma)
        assert _count_rejected(test_df, bounds, offsets=offsets) == 0, f"Rows rejected at +{sigma} sigma"

    # Obviously corrupt reading s4 = 9999 must still be rejected
    lo, hi = bounds["s4"]
    assert not (lo <= 9999.0 <= hi)
