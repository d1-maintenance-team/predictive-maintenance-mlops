"""Replay official FD001 telemetry to Mosquitto for streaming demonstrations."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ml.common.cmapss import load_cmapss
from ml.common.labels import USEFUL_SENSORS

ROOT = Path(__file__).resolve().parents[1]
DRIFT_SENSORS = ("s4", "s7", "s11", "s12", "s15")


def make_sensor_offsets(training, drift_sigma: float = 2.5) -> dict[str, float]:
    """Calculate drift offsets from training sensor population standard deviations."""
    stds = training[USEFUL_SENSORS].std(ddof=0)
    return {sensor: float(drift_sigma * stds[sensor]) for sensor in DRIFT_SENSORS}


def make_message(row, offsets: dict[str, float] | None = None, event_ts: float | None = None) -> dict:
    offsets = offsets or {}
    values = row._asdict() if hasattr(row, "_asdict") else row
    return {
        "engine_id": int(values["engine_id"]),
        "cycle": int(values["cycle"]),
        "setting_1": float(values["setting1"]),
        "setting_2": float(values["setting2"]),
        "setting_3": float(values["setting3"]),
        "sensors": {
            sensor: float(values[sensor] + offsets.get(sensor, 0.0))
            for sensor in USEFUL_SENSORS
        },
        "event_ts": float(time.time() if event_ts is None else event_ts),
    }


def selected_rows(data, engine_selection: str):
    if engine_selection.strip().lower() == "all":
        ids = sorted(data.engine_id.unique())
    else:
        try:
            ids = sorted({int(item.strip()) for item in engine_selection.split(",") if item.strip()})
        except ValueError as exc:
            raise ValueError("--engines must be 'all' or comma-separated positive engine IDs") from exc
        if not ids or any(eid < 1 for eid in ids):
            raise ValueError("At least one positive engine ID is required")
        missing = sorted(set(ids) - set(data.engine_id.unique()))
        if missing:
            raise ValueError(f"Unknown engine IDs in selection: {missing}")
    for engine_id in ids:
        group = data[data.engine_id == engine_id].sort_values("cycle")
        yield from group.itertuples(index=False)


def replay(args):
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise RuntimeError("MQTT replay needs paho-mqtt; install requirements.txt in the project virtualenv") from exc
    training = load_cmapss(args.train)
    test = load_cmapss(args.input)
    offsets = make_sensor_offsets(training, args.drift_sigma) if args.drift else {}
    client = mqtt.Client(client_id=f"fd001-replay-{int(time.time())}")
    client.connect(args.host, args.port, keepalive=60)
    client.loop_start()
    interval = 1.0 / args.rate
    count = 0
    try:
        last_sent = time.monotonic()
        for row in selected_rows(test, args.engines):
            message = make_message(row, offsets=offsets)
            topic = f"turbofan/raw/{message['engine_id']}"
            info = client.publish(topic, json.dumps(message, allow_nan=False), qos=1)
            info.wait_for_publish(timeout=10)
            if info.rc != mqtt.MQTT_ERR_SUCCESS:
                raise RuntimeError(f"MQTT publish failed ({info.rc}) on {topic}")
            count += 1
            if args.limit > 0 and count >= args.limit:
                break
            wait = interval - (time.monotonic() - last_sent)
            if wait > 0:
                time.sleep(wait)
            last_sent = time.monotonic()
    finally:
        client.loop_stop()
        client.disconnect()
    print(f"Published {count} cycles to turbofan/raw/<engine_id>; drift={args.drift}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(ROOT / "data" / "test_FD001.txt"))
    parser.add_argument("--train", default=str(ROOT / "data" / "train_FD001.txt"))
    parser.add_argument("--host", default=os.getenv("MQTT_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MQTT_PORT", "1884")))
    parser.add_argument("--rate", type=float, default=1.0, help="Messages per second")
    parser.add_argument("--engines", default="all", help="all or comma-separated engine IDs")
    parser.add_argument("--drift", action="store_true", help="Add +2.5 training standard deviations to five sensors")
    parser.add_argument("--drift-sigma", type=float, default=2.5)
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum messages")
    args = parser.parse_args()
    if args.rate <= 0 or args.port < 1 or args.port > 65535:
        parser.error("--rate must be positive and --port must be 1..65535")
    return args


if __name__ == "__main__":
    replay(parse_args())
