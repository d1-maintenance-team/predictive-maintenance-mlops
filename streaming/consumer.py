"""Kafka KRaft consumer -> Event-Time Rolling Buffer -> FastAPI (batched trajectory) -> InfluxDB 2 (manual at-least-once commits)."""

from __future__ import annotations

import argparse
import collections
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
from kafka import KafkaConsumer, KafkaProducer

from ml.common.health import load_thresholds
from ml.common.labels import USEFUL_SENSORS
from streaming.windowing import EngineRollingBuffer


class LiveWindowRecorder:
    """Maintains a rolling CSV of the latest live sensor rows for Evidently drift monitoring."""

    def __init__(self, csv_path: str | Path = "data/live_window.csv", max_rows: int = 1000, flush_every: int = 25):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: collections.deque[dict[str, float]] = collections.deque(maxlen=max_rows)
        self.flush_every = flush_every
        self._since_flush = 0

    def append(self, flat_row: dict[str, Any]) -> None:
        record = {s: float(flat_row[s]) for s in USEFUL_SENSORS if s in flat_row}
        if len(record) == len(USEFUL_SENSORS):
            self.rows.append(record)
            self._since_flush += 1
            if self._since_flush >= self.flush_every:
                self.flush()

    def flush(self) -> None:
        if self.rows:
            pd.DataFrame(list(self.rows)).to_csv(self.csv_path, index=False)
            self._since_flush = 0


def load_monitoring_truth_table(data_dir: str | Path = "data") -> dict[int, tuple[int, float]]:
    """Monitoring-only truth lookup for FD001 test engines (F1).

    Returns {engine_id: (last_cycle, final_rul)} so true_rul(cycle) = final_rul + (last_cycle - cycle).
    NEVER passed to models, scalers, or retraining.
    """
    d = Path(data_dir)
    test_path = d / "test_FD001.txt"
    rul_path = d / "RUL_FD001.txt"
    if not test_path.exists() or not rul_path.exists():
        return {}
    max_cycles: dict[int, int] = {}
    for line in test_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            eid, cyc = int(parts[0]), int(parts[1])
            if cyc > max_cycles.get(eid, 0):
                max_cycles[eid] = cyc
    ruls = [float(x) for x in rul_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    table: dict[int, tuple[int, float]] = {}
    for idx, final_rul in enumerate(ruls, start=1):
        if idx in max_cycles:
            table[idx] = (max_cycles[idx], final_rul)
    return table


def build_influx_point(
    engine_id: int,
    cycle: int,
    prediction: dict[str, Any],
    latest_row: dict[str, Any],
    event_lag_s: float,
    is_padded: bool = False,
    dataset: str = "test",
    truth_table: dict[int, tuple[int, float]] | None = None,
) -> Point:
    pred_rul = float(prediction["predicted_rul"])
    pt = (
        Point("engine_health")
        .tag("dataset", str(dataset))
        .tag("engine_id", str(engine_id))
        .tag("status", str(prediction["status"]))
        .tag("model_version", str(prediction.get("model_version", "unknown")))
        .field("cycle", int(cycle))
        .field("predicted_rul", pred_rul)
        .field("status_code", int(prediction["status_code"]))
        .field("is_padded", int(is_padded))
        .field("latency_ms", float(prediction.get("latency_ms", 0.0)))
        .field("event_lag_s", float(event_lag_s))
    )
    if prediction.get("rul_low") is not None:
        pt = pt.field("rul_low", float(prediction["rul_low"]))
    if prediction.get("rul_high") is not None:
        pt = pt.field("rul_high", float(prediction["rul_high"]))
    if dataset == "test" and truth_table and engine_id in truth_table:
        last_cyc, final_rul = truth_table[engine_id]
        rul_cap = float(load_thresholds()["rul_cap"])
        true_rul = float(final_rul + (last_cyc - int(cycle)))
        true_rul_capped = min(true_rul, rul_cap)
        err = pred_rul - true_rul
        err_capped = pred_rul - true_rul_capped
        pt = (
            pt.field("true_rul", true_rul)
            .field("abs_error", abs(err))
            .field("sq_error", err * err)
            .field("true_rul_capped", true_rul_capped)
            .field("abs_error_capped", abs(err_capped))
            .field("sq_error_capped", err_capped * err_capped)
        )
    for s in USEFUL_SENSORS:
        if s in latest_row:
            pt = pt.field(s, float(latest_row[s]))
    return pt


def post_json_with_retry(session: requests.Session, url: str, payload: dict[str, Any], retries: int = 3) -> Any:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.post(url, json=payload, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.5 * attempt)
    raise RuntimeError(f"FastAPI {url} failed after {retries} attempts: {last_exc}") from last_exc


def run_consumer(args: argparse.Namespace) -> None:
    print(
        f"[Consumer] Kafka={args.kafka_bootstrap} topic={args.topic} | "
        f"FastAPI={args.api_url} | InfluxDB={args.influx_url} bucket={args.influx_bucket} (manual_commit=True, batch={args.batch_size})"
    )

    consumer = KafkaConsumer(
        args.topic,
        bootstrap_servers=args.kafka_bootstrap,
        group_id=args.group_id,
        auto_offset_reset=args.offset_reset,
        enable_auto_commit=False,
    )
    dlq_topic = os.getenv("KAFKA_DLQ_TOPIC", f"{args.topic}-dlq")
    dlq_producer = KafkaProducer(bootstrap_servers=args.kafka_bootstrap, acks="all")

    def _send_to_dlq(raw_value: bytes | None, reason: str, key: bytes | None = None) -> None:
        try:
            dlq_producer.send(
                dlq_topic,
                key=key,
                value=raw_value or b"",
                headers=[("error", reason.encode("utf-8"))],
            ).get(timeout=5)
            print(f"[DLQ] Routed malformed message to {dlq_topic}: {reason}")
        except Exception as exc:
            print(f"[DLQ ERROR] Failed to publish to {dlq_topic}: {exc}")

    influx = InfluxDBClient(url=args.influx_url, token=args.influx_token, org=args.influx_org)
    write_api = influx.write_api(write_options=SYNCHRONOUS)
    session = requests.Session()

    # Keep one rolling buffer per dataset so test engine 1 and train engine 1 never merge
    buffers: dict[str, EngineRollingBuffer] = {}

    def get_buffer(dataset: str) -> EngineRollingBuffer:
        buf = buffers.get(dataset)
        if buf is None:
            buf = EngineRollingBuffer(
                window_size=args.window_size,
                ema_warmup=360,
                min_cycles_to_predict=args.min_cycles,
                late_horizon=args.late_horizon,
            )
            buffers[dataset] = buf
        return buf

    recorder = LiveWindowRecorder(csv_path=args.live_csv, max_rows=args.live_max_rows)
    truth_table = load_monitoring_truth_table("data")
    traj_url = f"{args.api_url.rstrip('/')}/predict/trajectory"

    state = sqlite3.connect(os.getenv("WINDOW_DB", "data/window_state.sqlite"))
    state.execute(
        "CREATE TABLE IF NOT EXISTS prefixes (namespace TEXT, engine INTEGER, "
        "rows TEXT NOT NULL, PRIMARY KEY(namespace, engine))"
    )

    def _ns(dataset: str) -> str:
        return json.dumps([args.topic, args.group_id, dataset])

    for raw_ns, engine, encoded in state.execute("SELECT namespace, engine, rows FROM prefixes"):
        try:
            parts = json.loads(raw_ns)
            if isinstance(parts, list) and len(parts) >= 2 and parts[0] == args.topic and parts[1] == args.group_id:
                ds = parts[2] if len(parts) >= 3 else "test"
                get_buffer(ds).restore(engine, json.loads(encoded))
        except Exception:
            continue

    def checkpoint_many(touched: set[tuple[str, int]]) -> None:
        with state:
            for ds, eid in touched:
                state.execute(
                    "INSERT OR REPLACE INTO prefixes VALUES (?, ?, ?)",
                    (_ns(ds), eid, json.dumps(get_buffer(ds).history(eid))),
                )
        consumer.commit()

    processed = 0
    idle_start = time.monotonic()
    try:
        while True:
            polled = consumer.poll(timeout_ms=250, max_records=args.batch_size)
            records = [rec for batch in polled.values() for rec in batch]
            if not records:
                if args.timeout_ms > 0 and (time.monotonic() - idle_start) * 1000.0 >= args.timeout_ms:
                    break
                continue
            idle_start = time.monotonic()

            # Group ready updates by (dataset, engine_id) so each engine is scored in 1 causal trajectory pass
            touched: set[tuple[str, int]] = set()
            ready_groups: dict[tuple[str, int], list[tuple[Any, Any, dict[str, Any]]]] = collections.defaultdict(list)
            for record in records:
                try:
                    msg = json.loads(record.value.decode("utf-8")) if isinstance(record.value, (bytes, bytearray)) else record.value
                    if not isinstance(msg, dict) or "engine_id" not in msg or "cycle" not in msg or not isinstance(msg.get("sensors"), dict):
                        raise ValueError("Missing required fields (engine_id, cycle, sensors)")
                except Exception as exc:
                    _send_to_dlq(record.value if isinstance(record.value, (bytes, bytearray)) else str(record.value).encode("utf-8"), str(exc), key=record.key)
                    continue
                ds = str(msg.get("dataset", "test"))
                buf = get_buffer(ds)
                update = buf.add(msg)

                if update.dropped_late:
                    print(f"[LATE DROP] {ds} Engine {update.engine_id} cycle {update.arrived_cycle}")
                    continue
                if update.is_duplicate:
                    continue
                if update.out_of_order_fixed:
                    print(f"[REORDERED] {ds} Engine {update.engine_id} delayed cycle {update.arrived_cycle} restored in buffer")

                flat = EngineRollingBuffer._flatten_event(msg)
                if ds != "itest":
                    recorder.append(flat)
                touched.add((ds, update.engine_id))

                if update.ready and update.window is not None:
                    ready_groups[(ds, update.engine_id)].append((record, update, msg))

            points_by_bucket: dict[str, list[Point]] = collections.defaultdict(list)
            try:
                for (ds, eid), items in ready_groups.items():
                    buf = get_buffer(ds)
                    full_window = sorted(buf.history(eid), key=lambda r: r["cycle"])
                    target_cycles = sorted({int(upd.cycle) for _, upd, _ in items})
                    preds_list = post_json_with_retry(
                        session,
                        traj_url,
                        {"engine_id": eid, "target_cycles": target_cycles, "window": full_window},
                    )
                    pred_by_cycle = {int(p["cycle"]): p for p in preds_list}
                    row_by_cycle = {int(r["cycle"]): r for r in full_window}
                    target_bucket = f"{args.influx_bucket}-test" if ds == "itest" else args.influx_bucket
                    for record, upd, msg in items:
                        pred = pred_by_cycle.get(int(upd.cycle))
                        if pred is None:
                            continue
                        pt = build_influx_point(
                            engine_id=eid,
                            cycle=upd.cycle,
                            prediction=pred,
                            latest_row=row_by_cycle.get(int(upd.cycle), upd.window[-1]),
                            event_lag_s=upd.event_lag_s,
                            is_padded=upd.is_padded,
                            dataset=ds,
                            truth_table=truth_table,
                        )
                        for counter in ("duplicates_ignored", "late_dropped", "out_of_order_fixed"):
                            pt.field(counter, buf.stats[counter])
                        pt.field("event_ts", float(msg.get("event_ts", record.timestamp / 1000)))
                        pt.field("received_ts", time.time())
                        pt.time(record.timestamp * 1_000_000 + record.offset % 1_000_000)
                        points_by_bucket[target_bucket].append(pt)
                        processed += 1

                    last_upd = items[-1][1]
                    last_pred = pred_by_cycle.get(int(last_upd.cycle))
                    if last_pred:
                        print(
                            f"[PRED] {ds} Engine {eid:03d} | Cycle {last_upd.cycle:03d} (batch={len(items)}) | "
                            f"RUL={last_pred['predicted_rul']:6.2f} ({last_pred['status']}) | "
                            f"lag={last_upd.event_lag_s:.2f}s | api={last_pred['latency_ms']}ms/row"
                        )

                for bkt, pts in points_by_bucket.items():
                    if bkt == f"{args.influx_bucket}-test":
                        try:
                            write_api.write(bucket=bkt, org=args.influx_org, record=pts)
                        except Exception as exc:
                            print(f"[ITEST SKIP] {bkt}: {exc}")
                    else:
                        write_api.write(bucket=bkt, org=args.influx_org, record=pts)
                checkpoint_many(touched)
            except Exception as exc:
                print(f"[PROCESSING ERROR - OFFSET UNCOMMITTED] {exc}")
                raise

            if args.max_predictions > 0 and processed >= args.max_predictions:
                break
    except KeyboardInterrupt:
        print("\n[Consumer] Stopping gracefully...")
    finally:
        recorder.flush()
        state.close()
        consumer.close()
        influx.close()
        print(f"[Consumer] Finished. Processed={processed}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kafka KRaft -> FastAPI -> InfluxDB 2 RUL consumer")
    p.add_argument("--kafka-bootstrap", default=os.getenv("KAFKA_BOOTSTRAP", "localhost:9092"))
    p.add_argument("--topic", default=os.getenv("KAFKA_TOPIC", "turbofan-telemetry"))
    p.add_argument("--group-id", default=os.getenv("KAFKA_GROUP_ID", "rul-inference-group"))
    p.add_argument("--offset-reset", choices=["earliest", "latest"], default="earliest")
    p.add_argument("--window-size", type=int, default=40)
    p.add_argument("--min-cycles", type=int, default=int(os.getenv("MIN_CYCLES_TO_PREDICT", "5")))
    p.add_argument("--late-horizon", type=int, default=int(os.getenv("LATE_HORIZON", "400")))
    p.add_argument("--batch-size", type=int, default=int(os.getenv("CONSUMER_BATCH_SIZE", "64")))
    p.add_argument("--api-url", default=os.getenv("FASTAPI_URL", "http://localhost:8000"))
    p.add_argument("--influx-url", default=os.getenv("INFLUX_URL", "http://localhost:8086"))
    p.add_argument("--influx-token", default=os.getenv("INFLUX_TOKEN"))
    p.add_argument("--influx-org", default=os.getenv("INFLUX_ORG", "predictive-maintenance"))
    p.add_argument("--influx-bucket", default=os.getenv("INFLUX_BUCKET", "engine-metrics"))
    p.add_argument("--live-csv", default="data/live_window.csv")
    p.add_argument("--live-max-rows", type=int, default=1000)
    p.add_argument("--max-predictions", type=int, default=0, help="Stop after N predictions (0=infinite)")
    p.add_argument("--timeout-ms", type=int, default=0, help="Consumer idle timeout in ms (0=wait forever)")
    args = p.parse_args()
    if not args.influx_token:
        p.error("--influx-token or INFLUX_TOKEN environment variable is required")
    return args


if __name__ == "__main__":
    run_consumer(parse_args())
