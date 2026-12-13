"""Evidently sensor-drift monitor with minimum-data and retraining cooldown gates."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ml.common.labels import USEFUL_SENSORS, load_fd001_train

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = ROOT / "data" / "reference_fd001.csv"
DEFAULT_LIVE = ROOT / "data" / "live_window.csv"
OUT_DIR = ROOT / "monitoring"
MIN_OBSERVATIONS = 20


def _read_sensor_data(path: Path, label: str, min_rows: int = MIN_OBSERVATIONS):
    if not path.exists():
        return None, f"{label} file is missing: {path}"
    frame = pd.read_csv(path)
    missing = [sensor for sensor in USEFUL_SENSORS if sensor not in frame.columns]
    if missing:
        return None, f"{label} missing required useful sensors: {missing}"
    frame = frame.loc[:, USEFUL_SENSORS].apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < min_rows:
        return None, f"{label} has {len(frame)} finite rows; need at least {min_rows}"
    return frame, None


def _cooldown_remaining(state_path: Path, now: float, cooldown_seconds: float) -> float:
    if not state_path.exists():
        return 0.0
    try:
        last_trigger = float(json.loads(state_path.read_text(encoding="utf-8"))["last_triggered_epoch"])
    except (ValueError, KeyError, json.JSONDecodeError):
        return 0.0
    return max(0.0, cooldown_seconds - (now - last_trigger))


def check_drift(
    reference_path: str | Path = DEFAULT_REFERENCE,
    live_path: str | Path = DEFAULT_LIVE,
    *,
    drift_share_threshold: float = 0.3,
    p_value_threshold: float = 0.05,
    cooldown_hours: float = 24.0,
    dry_run: bool = False,
    state_path: str | Path = OUT_DIR / ".drift_cooldown.json",
) -> dict:
    if not 0 < drift_share_threshold <= 1:
        raise ValueError("drift_share_threshold must be in (0, 1]")
    if not 0 < p_value_threshold < 1 or cooldown_hours < 0:
        raise ValueError("p_value_threshold must be in (0, 1) and cooldown_hours cannot be negative")
    reference, error = _read_sensor_data(Path(reference_path), "reference")
    live, live_error = _read_sensor_data(Path(live_path), "live")
    if error or live_error:
        result = {"status": "insufficient_data", "reason": error or live_error, "retraining_triggered": False}
        print(result["reason"])
        return result

    from evidently import Dataset, Report
    from evidently.presets import DataDriftPreset
    report = Report([DataDriftPreset(
        columns=USEFUL_SENSORS,
        num_threshold=p_value_threshold,
        threshold=drift_share_threshold,
    )])
    snapshot = report.run(Dataset.from_pandas(live), Dataset.from_pandas(reference))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = OUT_DIR / "drift_report.html"
    json_path = OUT_DIR / "drift_results.json"
    snapshot.save_html(str(html_path))
    report_payload = snapshot.dict()
    per_sensor = {}
    for sensor in USEFUL_SENSORS:
        stat = ks_2samp(reference[sensor].to_numpy(), live[sensor].to_numpy())
        per_sensor[sensor] = {"ks_statistic": float(stat.statistic), "p_value": float(stat.pvalue), "drifted": bool(stat.pvalue < p_value_threshold)}
    drifted = [sensor for sensor, values in per_sensor.items() if values["drifted"]]
    share = len(drifted) / len(USEFUL_SENSORS)
    detected = share >= drift_share_threshold
    state = Path(state_path)
    now = time.time()
    remaining = _cooldown_remaining(state, now, cooldown_hours * 3600.0)
    triggered = False
    retrain_result = None
    if detected and not dry_run and remaining <= 0:
        # Import at trigger time to avoid a monitoring/retraining import cycle.
        from monitoring.retrain_pipeline import run_retraining_pipeline
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"last_triggered_epoch": now, "last_triggered_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n", encoding="utf-8")
        retrain_result = run_retraining_pipeline(fast_demo=True)
        triggered = True
    payload = {
        "status": "drift_detected" if detected else "stable",
        "reference_path": str(reference_path), "live_path": str(live_path),
        "reference_rows": len(reference), "live_rows": len(live),
        "drift_share_threshold": drift_share_threshold,
        "p_value_threshold": p_value_threshold,
        "drifted_features": drifted, "drifted_feature_share": share,
        "per_sensor_ks": per_sensor,
        "evidently_report": report_payload,
        "html_report": str(html_path),
        "cooldown_remaining_seconds": remaining,
        "retraining_triggered": triggered,
        "retraining_result": retrain_result,
        "dry_run": dry_run,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Drifted features ({len(drifted)}/{len(USEFUL_SENSORS)}): {drifted}")
    print(f"Evidently HTML report: {html_path}")
    return payload


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE))
    parser.add_argument("--live", default=str(DEFAULT_LIVE))
    parser.add_argument("--drift-share-threshold", type=float, default=0.3)
    parser.add_argument("--p-value-threshold", type=float, default=0.05)
    parser.add_argument("--cooldown-hours", type=float, default=24.0)
    parser.add_argument("--interval-seconds", type=float, default=300.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--build-reference-from-train", action="store_true", help="Create the default sensor reference CSV from data/train_FD001.txt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.build_reference_from_train:
        train = load_fd001_train(data_dir=str(ROOT / "data"), rul_cap=125)
        reference = Path(args.reference)
        reference.parent.mkdir(parents=True, exist_ok=True)
        train[USEFUL_SENSORS].to_csv(reference, index=False)
        print(f"Wrote {len(train)} training sensor rows to reference: {reference}")
    while True:
        try:
            check_drift(
                args.reference, args.live,
                drift_share_threshold=args.drift_share_threshold,
                p_value_threshold=args.p_value_threshold,
                cooldown_hours=args.cooldown_hours,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            print(f"Drift check failed: {exc}")
        if args.once:
            break
        time.sleep(max(1.0, args.interval_seconds))
