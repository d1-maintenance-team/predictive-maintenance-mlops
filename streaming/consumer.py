"""Kafka KRaft consumer -> Event-Time Rolling Buffer -> FastAPI -> InfluxDB 2 (manual at-least-once commits)."""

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
from kafka import KafkaConsumer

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


def build_influx_point(
    engine_id: int,
    cycle: int,
    prediction: dict[str, Any],
    latest_row: dict[str, Any],
    event_lag_s: float,
    is_padded: bool = False,
) -> Point:
    pt = (
        Point("engine_health")
        .tag("engine_id", str(engine_id))
        .tag("status", str(prediction["status"]))
        .tag("model_version", str(prediction.get("model_version", "unknown")))
        .field("cycle", int(cycle))
        .field("predicted_rul", float(prediction["predicted_rul"]))
        .field("status_code", int(prediction["status_code"]))
        .field("is_padded", int(is_padded))
        .field("latency_ms", float(prediction.get("latency_ms", 0.0)))
        .field("event_lag_s", float(event_lag_s))
    )
    for s in USEFUL_SENSORS:
        if s in latest_row:
            pt = pt.field(s, float(latest_row[s]))
    return pt


def post_predict_with_retry(session: requests.Session, url: str, payload: dict[str, Any], retries: int = 3) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.post(url, json=payload, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.5 * attempt)
    raise RuntimeError(f"FastAPI /predict failed after {retries} attempts: {last_exc}") from last_exc


def run_consumer(args: argparse.Namespace) -> None:
    print(
        f"[Consumer] Kafka={args.kafka_bootstrap} topic={args.topic} | "
        f"FastAPI={args.api_url} | InfluxDB={args.influx_url} bucket={args.influx_bucket} (manual_commit=True)"
    )

    consumer = KafkaConsumer(
        args.topic,
        bootstrap_servers=args.kafka_bootstrap,
        group_id=args.group_id,
        auto_offset_reset=args.offset_reset,
        enable_auto_commit=False,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        consumer_timeout_ms=args.timeout_ms if args.timeout_ms > 0 else float("inf"),
    )

    influx = InfluxDBClient(url=args.influx_url, token=args.influx_token, org=args.influx_org)
    write_api = influx.write_api(write_options=SYNCHRONOUS)
    session = requests.Session()

    buffer = EngineRollingBuffer(
        window_size=args.window_size,
        ema_warmup=360,
        min_cycles_to_predict=args.min_cycles,
        late_horizon=args.late_horizon,
    )
    recorder = LiveWindowRecorder(csv_path=args.live_csv, max_rows=args.live_max_rows)
    predict_url = f"{args.api_url.rstrip('/')}/predict"

    # Store only acknowledged engine prefixes. A failed write leaves the previous
    # prefix intact so Kafka redelivery can recompute the same endpoint.
    state = sqlite3.connect(os.getenv("WINDOW_DB", "data/window_state.sqlite"))
    state.execute("CREATE TABLE IF NOT EXISTS prefixes (namespace TEXT, engine INTEGER, "
                  "rows TEXT NOT NULL, PRIMARY KEY(namespace, engine))")
    namespace = json.dumps([args.topic, args.group_id])
    for engine, encoded in state.execute("SELECT engine, rows FROM prefixes WHERE namespace=?", (namespace,)):
        buffer.restore(engine, json.loads(encoded))

    def checkpoint(engine):
        with state:
            state.execute("INSERT OR REPLACE INTO prefixes VALUES (?, ?, ?)",
                          (namespace, engine, json.dumps(buffer.history(engine))))
        consumer.commit()

    processed = 0
    try:
        for record in consumer:
            msg = record.value
            update = buffer.add(msg)

            if update.dropped_late:
                print(f"[LATE DROP] Engine {update.engine_id} cycle {update.arrived_cycle}")
                consumer.commit()
                continue
            if update.is_duplicate:
                consumer.commit()
                continue
            if update.out_of_order_fixed:
                print(f"[REORDERED] Engine {update.engine_id} delayed cycle {update.arrived_cycle} restored in buffer")

            flat = EngineRollingBuffer._flatten_event(msg)
            recorder.append(flat)

            if not update.ready or update.window is None:
                checkpoint(update.engine_id)
                continue

            payload = {
                "engine_id": update.engine_id,
                "cycle": update.cycle,
                "window": update.window,
            }
            try:
                pred = post_predict_with_retry(session, predict_url, payload, retries=3)
                point = build_influx_point(
                    engine_id=update.engine_id,
                    cycle=update.cycle,
                    prediction=pred,
                    latest_row=update.window[-1],
                    event_lag_s=update.event_lag_s,
                    is_padded=update.is_padded,
                )
                for counter in ("duplicates_ignored", "late_dropped", "out_of_order_fixed"):
                    point.field(counter, buffer.stats[counter])
                point.field("event_ts", float(msg.get("event_ts", record.timestamp / 1000)))
                point.field("received_ts", time.time())
                point.time(record.timestamp * 1_000_000 + record.offset % 1_000_000)
                write_api.write(bucket=args.influx_bucket, org=args.influx_org, record=point)
                # Commit Kafka offset ONLY after both FastAPI inference and InfluxDB write succeed!
                checkpoint(update.engine_id)
                processed += 1
            except Exception as exc:
                # Do NOT commit offset -> message remains unconsumed for safe retry instead of silent loss
                print(f"[PROCESSING ERROR - OFFSET UNCOMMITTED] Engine {update.engine_id} cycle {update.cycle}: {exc}")
                raise

            pad_tag = " [warmup-padded]" if update.is_padded else ""
            print(
                f"[PRED] Engine {update.engine_id:03d} | Cycle {update.cycle:03d} | "
                f"RUL={pred['predicted_rul']:6.2f} ({pred['status']}){pad_tag} | "
                f"lag={update.event_lag_s:.3f}s | api={pred['latency_ms']}ms"
            )
            if args.max_predictions > 0 and processed >= args.max_predictions:
                break
    except KeyboardInterrupt:
        print("\n[Consumer] Stopping gracefully...")
    finally:
        recorder.flush()
        state.close()
        consumer.close()
        influx.close()
        print(f"[Consumer] Finished. Stats: {buffer.stats}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kafka KRaft -> FastAPI -> InfluxDB 2 RUL consumer")
    p.add_argument("--kafka-bootstrap", default=os.getenv("KAFKA_BOOTSTRAP", "localhost:9092"))
    p.add_argument("--topic", default=os.getenv("KAFKA_TOPIC", "turbofan-telemetry"))
    p.add_argument("--group-id", default=os.getenv("KAFKA_GROUP_ID", "rul-inference-group"))
    p.add_argument("--offset-reset", choices=["earliest", "latest"], default="earliest")
    p.add_argument("--window-size", type=int, default=40)
    p.add_argument("--min-cycles", type=int, default=int(os.getenv("MIN_CYCLES_TO_PREDICT", "5")))
    p.add_argument("--late-horizon", type=int, default=int(os.getenv("LATE_HORIZON", "400")))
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
