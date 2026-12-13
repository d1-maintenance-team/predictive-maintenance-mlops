"""Unit tests verifying A1 Node-RED per-sensor bounds (1x training range margin)."""

from __future__ import annotations

import json
import re
import subprocess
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


def test_nodered_f9_stuck_jump_and_missing_cycle_rules() -> None:
    """Execute the real Node-RED fd001-validate JS function via Node.js (F9)."""
    flows = json.loads((ROOT / "infrastructure" / "nodered" / "flows.json").read_text(encoding="utf-8"))
    validate_node = next(n for n in flows if n.get("id") == "fd001-validate")
    func_src = validate_node["func"]

    test_df = load_cmapss(ROOT / "data" / "test_FD001.txt")
    e31 = test_df[test_df["engine_id"] == 31].sort_values("cycle").reset_index(drop=True)
    clean_msgs = [
        {
            "engine_id": 31,
            "cycle": int(r["cycle"]),
            "setting_1": float(r["setting1"]),
            "setting_2": float(r["setting2"]),
            "setting_3": float(r["setting3"]),
            "event_ts": 1700000000.0 + int(r["cycle"]),
            "sensors": {s: float(r[s]) for s in USEFUL_SENSORS},
        }
        for _, r in e31.iterrows()
    ]

    harness = """
const fs = require('fs');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
const fn = new Function('msg', 'flow', 'node', data.func);
const runStream = (msgs) => {
  const store = {};
  const flow = { get: k => store[k], set: (k, v) => { store[k] = v; } };
  const warns = [];
  const node = { warn: m => warns.push(String(m)) };
  let ok = 0, rej = 0, reasons = [];
  for (const p of msgs) {
    const out = fn({ payload: p }, flow, node);
    if (out[0]) ok++;
    else { rej++; reasons.push(out[1].validation_error); }
  }
  return { ok, rej, reasons, warns };
};
const clean = runStream(data.clean);

// Stuck sensor: 12 identical cycles on engine 999
const base = JSON.parse(JSON.stringify(data.clean[0]));
base.engine_id = 999;
const stuckMsgs = Array.from({length: 12}, (_, i) => ({...JSON.parse(JSON.stringify(base)), cycle: i + 1}));
const stuck = runStream(stuckMsgs);

// Impossible single-cycle jump on s4 (inside wide bounds [1323, 1500], delta=160 > 0.75*(1500.73-1323.01)=133.29)
const j1 = JSON.parse(JSON.stringify(base)); j1.engine_id = 998; j1.cycle = 1; j1.sensors.s4 = 1330.0;
const j2 = JSON.parse(JSON.stringify(base)); j2.engine_id = 998; j2.cycle = 2; j2.sensors.s4 = 1495.0;
const jump = runStream([j1, j2]);

// Missing cycle gap (1 -> 5): should warn but pass
const g1 = JSON.parse(JSON.stringify(base)); g1.engine_id = 997; g1.cycle = 1;
const g2 = JSON.parse(JSON.stringify(base)); g2.engine_id = 997; g2.cycle = 5;
const gap = runStream([g1, g2]);

console.log(JSON.stringify({ clean, stuck, jump, gap }));
"""
    proc = subprocess.run(
        ["node", "-e", harness],
        input=json.dumps({"func": func_src, "clean": clean_msgs}),
        text=True,
        capture_output=True,
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res["clean"]["rej"] == 0, f"Unexpected rejections on clean engine 31: {res['clean']['reasons']}"
    assert res["stuck"]["rej"] == 1 and "stuck sensor" in res["stuck"]["reasons"][0]
    assert res["jump"]["rej"] == 1 and "jump" in res["jump"]["reasons"][0]
    assert res["gap"]["rej"] == 0 and any("Missing cycles" in w for w in res["gap"]["warns"])
