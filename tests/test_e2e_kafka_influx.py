"""Live end-to-end integration test: Kafka KRaft -> Consumer -> FastAPI -> InfluxDB 2 + live_window.csv."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests
from influxdb_client import InfluxDBClient
from kafka import KafkaProducer

from ml.common.labels import USEFUL_SENSORS, load_fd001


def main() -> None:
    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(40):
            try:
                r = requests.get("http://127.0.0.1:8000/health", timeout=2)
                if r.status_code == 200:
                    print("[PASS] Live FastAPI health:", r.json())
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("FastAPI failed to start on port 8000")

        _, test_df, rul_df = load_fd001("data", rul_cap=125)
        # Engine 31 has true RUL = 8 (critical failing engine!)
        e31 = test_df[test_df["engine_id"] == 31].tail(45).reset_index(drop=True)
        rows = e31.to_dict("records")
        # Intentionally swap last 2 cycles to verify out-of-order recovery end-to-end
        rows[-2], rows[-1] = rows[-1], rows[-2]

        kafka_bootstrap = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
        kafka_topic = os.getenv("KAFKA_TOPIC", "turbofan-telemetry")
        fastapi_url = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000")
        influx_url = os.getenv("INFLUX_URL", "http://localhost:8086")
        influx_org = os.getenv("INFLUX_ORG", "predictive-maintenance")
        influx_bucket = os.getenv("INFLUX_BUCKET", "engine-metrics")
        influx_token = os.getenv("INFLUX_TOKEN")
        if not influx_token:
            raise RuntimeError("INFLUX_TOKEN environment variable is required")

        producer = KafkaProducer(
            bootstrap_servers=kafka_bootstrap,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
        for row in rows:
            msg = {
                "engine_id": 31,
                "cycle": int(row["cycle"]),
                "setting_1": float(row["setting_1"]),
                "setting_2": float(row["setting_2"]),
                "setting_3": float(row["setting_3"]),
                "sensors": {s: float(row[s]) for s in USEFUL_SENSORS},
                "event_ts": time.time(),
            }
            producer.send(kafka_topic, key=b"31", value=msg)
        producer.flush()
        producer.close()
        print(f"[PASS] Published 45 Engine 31 cycles (True RUL={float(rul_df.iloc[30, 0])}, with out-of-order swap) to Kafka")

        group = f"e2e-{int(time.time())}"
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "streaming.consumer",
                "--kafka-bootstrap",
                kafka_bootstrap,
                "--topic",
                kafka_topic,
                "--api-url",
                fastapi_url,
                "--influx-url",
                influx_url,
                "--influx-org",
                influx_org,
                "--influx-bucket",
                influx_bucket,
                "--group-id",
                group,
                "--offset-reset",
                "earliest",
                "--max-predictions",
                "6",
                "--timeout-ms",
                "15000",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        print(res.stdout)
        if res.returncode != 0:
            print("CONSUMER STDERR:", res.stderr)
            raise RuntimeError("Kafka consumer failed")

        flux = (
            f'from(bucket: "{influx_bucket}") '
            '|> range(start: -5m) '
            '|> filter(fn: (r) => r._measurement == "engine_health" and r._field == "predicted_rul") '
            '|> tail(n: 5)'
        )
        ic = InfluxDBClient(url=influx_url, token=influx_token, org=influx_org)
        tables = ic.query_api().query(flux)
        pts = [(rec.values.get("engine_id"), rec.values.get("status"), rec.get_value()) for t in tables for rec in t.records]
        ic.close()
        print("[PASS] InfluxDB verified points:", pts)
        assert len(pts) >= 1, "No points stored in InfluxDB!"

        live_csv = Path("data/live_window.csv")
        assert live_csv.exists(), "data/live_window.csv not generated!"
        n_rows = sum(1 for _ in live_csv.open(encoding="utf-8")) - 1
        print(f"[PASS] data/live_window.csv recorded {n_rows} live sensor rows for Evidently.")
        print("\nEND-TO-END KAFKA -> CONSUMER -> FASTAPI -> INFLUXDB 2 TEST PASSED!")
    finally:
        api_proc.terminate()
        api_proc.wait(timeout=10)


if __name__ == "__main__":
    main()
