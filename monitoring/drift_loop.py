"""Scheduled Evidently drift monitor loop -> InfluxDB `drift` measurement + retraining trigger."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS

from ml.common.cmapss import load_cmapss
from monitoring.drift_calibration import build_live_like_reference
from monitoring.drift_detection import (
    DEFAULT_DRIFT_METHOD,
    DEFAULT_LIVE,
    DEFAULT_REFERENCE,
    DEFAULT_WASSERSTEIN_THRESHOLD,
    OUT_DIR,
    check_drift,
)

ROOT = Path(__file__).resolve().parents[1]


def ensure_reference(reference_path: Path, data_dir: Path) -> None:
    if reference_path.exists() and reference_path.stat().st_size > 0:
        return
    train_df = load_cmapss(data_dir / "train_FD001.txt")
    ref_df = build_live_like_reference(train_df, seed=42)
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    ref_df.to_csv(reference_path, index=False)
    print(f"[DriftLoop] Built live-like reference CSV ({len(ref_df)} rows) -> {reference_path}")


def write_drift_point(write_api, bucket: str, org: str, result: dict) -> None:
    retrain = result.get("retraining_result") or {}
    promoted = bool(retrain.get("promoted", False))
    n_drifted = int(result.get("n_drifted", 0))
    detected = bool(result.get("dataset_drift", False))
    decision_label = f"{n_drifted} / 14 — {'Dérive détectée' if detected else 'Stable'}"
    pt = (
        Point("drift")
        .tag("status", str(result.get("status", "unknown")))
        .tag("decision_source", str(result.get("decision_source", "evidently")))
        .field("drift_share", float(result.get("drifted_feature_share", 0.0)))
        .field("n_drifted", n_drifted)
        .field("dataset_drift", int(detected))
        .field("retrain_triggered", int(bool(result.get("retraining_triggered", False))))
        .field("promoted", int(promoted))
        .field("window_rows", int(result.get("live_rows", 0)))
        .field("decision_label", decision_label)
    )
    for sensor, info in (result.get("per_sensor_evidently") or {}).items():
        if isinstance(info, dict) and isinstance(info.get("score"), (int, float)):
            pt = pt.field(f"score_{sensor}", float(info["score"]))
    write_api.write(bucket=bucket, org=org, record=pt)


def run_once(args: argparse.Namespace, write_api=None) -> dict:
    ensure_reference(Path(args.reference), Path(args.data_dir))
    result = check_drift(
        reference_path=args.reference,
        live_path=args.live,
        drift_share_threshold=args.drift_share_threshold,
        p_value_threshold=args.p_value_threshold,
        num_method=args.num_method,
        num_threshold=args.num_threshold,
        cooldown_hours=args.cooldown_hours,
        dry_run=args.dry_run,
        out_dir=args.out_dir,
        mlflow_uri=args.mlflow_uri,
        api_url=args.api_url,
    )
    if write_api is not None and result.get("status") in ("drift_detected", "stable"):
        write_drift_point(write_api, args.influx_bucket, args.influx_org, result)
        print(
            f"[DriftLoop] Wrote InfluxDB `drift` point: n_drifted={result['n_drifted']}, "
            f"dataset_drift={result['dataset_drift']}, retrain={result['retraining_triggered']}"
        )
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=os.getenv("DATA_DIR", str(ROOT / "data")))
    p.add_argument("--reference", default=os.getenv("DRIFT_REFERENCE_CSV", str(DEFAULT_REFERENCE)))
    p.add_argument("--live", default=os.getenv("DRIFT_LIVE_CSV", str(DEFAULT_LIVE)))
    p.add_argument("--out-dir", default=os.getenv("DRIFT_REPORT_DIR", str(OUT_DIR)))
    p.add_argument("--interval-s", type=float, default=float(os.getenv("DRIFT_INTERVAL_S", "120")))
    p.add_argument("--cooldown-hours", type=float, default=float(os.getenv("DRIFT_COOLDOWN_HOURS", "0")))
    p.add_argument("--drift-share-threshold", type=float, default=float(os.getenv("DRIFT_SHARE_THRESHOLD", "0.3")))
    p.add_argument("--p-value-threshold", type=float, default=float(os.getenv("DRIFT_P_VALUE", "0.05")))
    p.add_argument("--num-method", default=os.getenv("DRIFT_METHOD", DEFAULT_DRIFT_METHOD))
    p.add_argument("--num-threshold", type=float, default=float(os.getenv("DRIFT_WASSERSTEIN_THRESHOLD", str(DEFAULT_WASSERSTEIN_THRESHOLD))))
    p.add_argument("--influx-url", default=os.getenv("INFLUX_URL", "http://localhost:8086"))
    p.add_argument("--influx-org", default=os.getenv("INFLUX_ORG", "predictive-maintenance"))
    p.add_argument("--influx-bucket", default=os.getenv("INFLUX_BUCKET", "engine-metrics"))
    p.add_argument("--influx-token", default=os.getenv("INFLUX_TOKEN", ""))
    p.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    p.add_argument("--api-url", default=os.getenv("FASTAPI_URL", "http://localhost:8000"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--once", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    influx = None
    write_api = None
    if args.influx_token:
        influx = InfluxDBClient(url=args.influx_url, token=args.influx_token, org=args.influx_org)
        write_api = influx.write_api(write_options=SYNCHRONOUS)

    print(
        f"[DriftLoop] Started | interval={args.interval_s}s | cooldown={args.cooldown_hours}h | "
        f"live={args.live} | out={args.out_dir}"
    )
    try:
        while True:
            try:
                run_once(args, write_api=write_api)
            except Exception as exc:
                print(f"[DriftLoop] Check error: {exc}")
            if args.once:
                break
            time.sleep(max(1.0, args.interval_s))
    except KeyboardInterrupt:
        print("[DriftLoop] Stopping gracefully...")
    finally:
        if influx is not None:
            influx.close()


if __name__ == "__main__":
    main()
