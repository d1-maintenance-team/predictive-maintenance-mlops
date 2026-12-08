"""Kafka KRaft consumer -> Event-Time Rolling Buffer -> FastAPI -> InfluxDB 2 + Live Drift CSV."""

from __future__ import annotations

import argparse
import collections
import json
import os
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
) -> Point:
    pt = (
        Point("engine_health")
        .tag("engine_id", str(engine_id))
        .tag("status", str(prediction["status"]))
        .field("cycle", int(cycle))
        .field("predicted_rul", float(prediction["predicted_rul"]))
        .field("status_code", int(prediction["status_code"]))
        .field("latency_ms", float(prediction.get("latency_ms", 0.0)))
        .field("event_lag_s", float(event_lag_s))
    )
    for s in USEFUL_SENSORS:
        if s in latest_row:
            pt = pt.field(s, float(latest_row[s]))
    return pt


def run_consumer(args: argparse.Namespace) -> None:
    print(
        f"[Consumer] Kafka={args.kafka_bootstrap} topic={args.topic} | "
        f"FastAPI={args.api_url} | InfluxDB={args.influx_url} bucket={args.influx_bucket}"
    )

    consumer = KafkaConsumer(
        args.topic,
        bootstrap_servers=args.kafka_bootstrap,
        group_id=args.group_id,
        auto_offset_reset=args.offset_reset,
        enable_auto_commit=True,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        consumer_timeout_ms=args.timeout_ms if args.timeout_ms > 0 else float("inf"),
    )

    influx = InfluxDBClient(url=args.influx_url, token=args.influx_token, org=args.influx_org)
    write_api = influx.write_api(write_options=SYNCHRONOUS)
    session = requests.Session()

    buffer = EngineRollingBuffer(window_size=args.window_size)
    recorder = LiveWindowRecorder(csv_path=args.live_csv, max_rows=args.live_max_rows)

    processed = 0
    try:
        for record in consumer:
            msg = record.value
            update = buffer.add(msg)

            if update.dropped_late:
                print(f"[LATE DROP] Engine {update.engine_id} cycle {update.arrived_cycle}")
                continue
            if update.is_duplicate:
                continue
            if update.out_of_order_fixed:
                print(f"[REORDERED] Engine {update.engine_id} delayed cycle {update.arrived_cycle} restored in buffer")

            flat = EngineRollingBuffer._flatten_event(msg)
            recorder.append(flat)

            if not update.ready or update.window is None:
                continue

            payload = {
                "engine_id": update.engine_id,
                "cycle": update.cycle,
                "window": update.window,
            }
            try:
                resp = session.post(f"{args.api_url.rstrip('/')}/predict", json=payload, timeout=10)
                resp.raise_for_status()
                pred = resp.json()
            except Exception as exc:
                print(f"[API ERROR] Engine {update.engine_id} cycle {update.cycle}: {exc}")
                continue

            point = build_influx_point(
                engine_id=update.engine_id,
                cycle=update.cycle,
                prediction=pred,
                latest_row=update.window[-1],
                event_lag_s=update.event_lag_s,
            )
            write_api.write(bucket=args.influx_bucket, org=args.influx_org, record=point)
            processed += 1

            print(
                f"[PRED] Engine {update.engine_id:03d} | Cycle {update.cycle:03d} | "
                f"RUL={pred['predicted_rul']:6.2f} ({pred['status']}) | "
                f"lag={update.event_lag_s:.3f}s | api={pred['latency_ms']}ms"
            )
            if args.max_predictions > 0 and processed >= args.max_predictions:
                break
    except KeyboardInterrupt:
        print("\n[Consumer] Stopping gracefully...")
    finally:
        recorder.flush()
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
    p.add_argument("--api-url", default=os.getenv("FASTAPI_URL", "http://localhost:8000"))
    p.add_argument("--influx-url", default=os.getenv("INFLUX_URL", "http://localhost:8086"))
    p.add_argument("--influx-token", default=os.getenv("INFLUX_TOKEN", "tdia2-super-secret-token"))
    p.add_argument("--influx-org", default=os.getenv("INFLUX_ORG", "tdia2"))
    p.add_argument("--influx-bucket", default=os.getenv("INFLUX_BUCKET", "turbofan_metrics"))
    p.add_argument("--live-csv", default="data/live_window.csv")
    p.add_argument("--live-max-rows", type=int, default=1000)
    p.add_argument("--max-predictions", type=int, default=0, help="Stop after N predictions (0=infinite)")
    p.add_argument("--timeout-ms", type=int, default=0, help="Consumer idle timeout in ms (0=wait forever)")
    return p.parse_args()


if __name__ == "__main__":
    run_consumer(parse_args())
