"""Replay official FD001 telemetry to Mosquitto for streaming demonstrations."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import ssl
import time
from pathlib import Path

import numpy as np

from ml.common.cmapss import load_cmapss
from ml.common.labels import USEFUL_SENSORS

ROOT = Path(__file__).resolve().parents[1]
DRIFT_SENSORS = ("s4", "s7", "s11", "s12", "s15")


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip())


def make_sensor_offsets(training, drift_sigma: float = 2.5) -> dict[str, float]:
    """Calculate drift offsets from training sensor population standard deviations."""
    stds = training[USEFUL_SENSORS].std(ddof=0)
    return {sensor: float(drift_sigma * stds[sensor]) for sensor in DRIFT_SENSORS}


def make_message(row, offsets: dict[str, float] | None = None, event_ts: float | None = None, dataset: str = "test") -> dict:
    offsets = offsets or {}
    values = row._asdict() if hasattr(row, "_asdict") else row
    return {
        "engine_id": int(values["engine_id"]),
        "cycle": int(values["cycle"]),
        "dataset": dataset,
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


def apply_fault_injections(
    messages: list[dict],
    *,
    seed: int = 42,
    shuffle_window: int = 0,
    delay_prob: float = 0.0,
    delay_cycles: int = 0,
    duplicate_prob: float = 0.0,
    outlier_prob: float = 0.0,
) -> tuple[list[tuple[dict, int]], dict[str, int]]:
    """Apply deterministic out-of-order, delay, duplicate, and outlier injections.

    Returns (events, stats) where each event is (message_dict, extra_delay_steps).
    """
    rng = random.Random(seed)
    ordered = [copy.deepcopy(m) for m in messages]
    stats = {"shuffled_blocks": 0, "delayed": 0, "duplicated": 0, "outliers": 0}

    if shuffle_window > 1:
        for start in range(0, len(ordered), shuffle_window):
            block = ordered[start : start + shuffle_window]
            if len(block) > 1:
                rng.shuffle(block)
                ordered[start : start + shuffle_window] = block
                stats["shuffled_blocks"] += 1

    emitted: list[tuple[dict, int]] = []
    delayed_queue: list[tuple[int, dict, int]] = []
    step = 0

    def _emit_one(msg: dict, delay_steps: int) -> None:
        out = copy.deepcopy(msg)
        if outlier_prob > 0.0 and rng.random() < outlier_prob:
            out["sensors"]["s4"] = 9999.0
            stats["outliers"] += 1
        emitted.append((out, delay_steps))
        if duplicate_prob > 0.0 and rng.random() < duplicate_prob:
            emitted.append((copy.deepcopy(out), delay_steps))
            stats["duplicated"] += 1

    for msg in ordered:
        step += 1
        still_waiting: list[tuple[int, dict, int]] = []
        for release_step, held_msg, held_steps in delayed_queue:
            if release_step <= step:
                _emit_one(held_msg, held_steps)
            else:
                still_waiting.append((release_step, held_msg, held_steps))
        delayed_queue = still_waiting

        if delay_prob > 0.0 and delay_cycles > 0 and rng.random() < delay_prob:
            delayed_queue.append((step + delay_cycles, msg, delay_cycles))
            stats["delayed"] += 1
        else:
            _emit_one(msg, 0)

    for _, held_msg, held_steps in sorted(delayed_queue, key=lambda item: item[0]):
        _emit_one(held_msg, held_steps)

    return emitted, stats


def replay(args):
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise RuntimeError("MQTT replay needs paho-mqtt; install requirements.txt in the project virtualenv") from exc
    training = load_cmapss(args.train)
    test = load_cmapss(args.input)
    offsets = make_sensor_offsets(training, args.drift_sigma) if args.drift else {}
    stds = training[USEFUL_SENSORS].std(ddof=0).to_dict()
    raw_messages = [make_message(row, offsets=(offsets if args.drift_mode == "offset" else None), dataset=args.dataset) for row in selected_rows(test, args.engines)]
    if args.drift and args.drift_mode != "offset" and raw_messages:
        rng_d = np.random.default_rng(args.seed)
        n_msg = len(raw_messages)
        first_vals = {s: raw_messages[0]["sensors"][s] for s in DRIFT_SENSORS}
        for idx, m in enumerate(raw_messages):
            if args.drift_mode == "gradual":
                frac = idx / max(1, n_msg - 1)
                for s in DRIFT_SENSORS:
                    m["sensors"][s] = float(m["sensors"][s] + frac * args.drift_sigma * stds[s])
            elif args.drift_mode == "noise":
                for s in DRIFT_SENSORS:
                    m["sensors"][s] = float(m["sensors"][s] + rng_d.normal(0.0, args.drift_sigma * stds[s]))
            elif args.drift_mode == "stuck":
                for s in DRIFT_SENSORS:
                    m["sensors"][s] = float(first_vals[s])
    events, inj_stats = apply_fault_injections(
        raw_messages,
        seed=args.seed,
        shuffle_window=args.shuffle_window,
        delay_prob=args.delay_prob,
        delay_cycles=args.delay_cycles,
        duplicate_prob=args.duplicate_prob,
        outlier_prob=args.outlier_prob,
    )
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"fd001-replay-{int(time.time())}")
    if args.user:
        client.username_pw_set(args.user, args.password)
    if args.tls:
        cafile = Path(args.cafile)
        if not cafile.is_absolute():
            cafile = ROOT / cafile
        client.tls_set(ca_certs=str(cafile), cert_reqs=ssl.CERT_REQUIRED)
    client.connect(args.host, args.port, keepalive=60)
    client.loop_start()
    interval = 1.0 / args.rate
    count = 0
    try:
        last_sent = time.monotonic()
        for message, delay_steps in events:
            message = copy.deepcopy(message)
            message["event_ts"] = float(time.time() - delay_steps * interval)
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
    print(f"Published {count} cycles to turbofan/raw/<engine_id>; drift={args.drift}; faults={inj_stats}")


def parse_args():
    _load_dotenv()
    default_tls = os.getenv("MQTT_TLS", "true").strip().lower() in ("1", "true", "yes")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["test", "train"], default="test", help="Dataset tag (test or train)")
    parser.add_argument("--input", default=None, help="Input C-MAPSS file (defaults to data/<dataset>_FD001.txt)")
    parser.add_argument("--train", default=str(ROOT / "data" / "train_FD001.txt"))
    parser.add_argument("--host", default=os.getenv("MQTT_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MQTT_PORT", "8883")))
    parser.add_argument("--tls", action=argparse.BooleanOptionalAction, default=default_tls, help="Enable TLS (default from MQTT_TLS)")
    parser.add_argument("--cafile", default=os.getenv("MQTT_CAFILE", "infrastructure/mosquitto/certs/ca.crt"))
    parser.add_argument("--user", default=os.getenv("MQTT_REPLAY_USER", "replay"))
    parser.add_argument("--password", default=os.getenv("MQTT_REPLAY_PASS", ""))
    parser.add_argument("--rate", type=float, default=1.0, help="Messages per second")
    parser.add_argument("--engines", default="all", help="all or comma-separated engine IDs")
    parser.add_argument("--drift", action="store_true", help="Inject simulated sensor drift into five sensors")
    parser.add_argument("--drift-mode", choices=["offset", "gradual", "noise", "stuck"], default="offset", help="Drift pattern (F5)")
    parser.add_argument("--drift-sigma", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for fault injection")
    parser.add_argument("--shuffle-window", type=int, default=0, help="Permute messages within blocks of K")
    parser.add_argument("--delay-prob", type=float, default=0.0, help="Probability of delaying a message")
    parser.add_argument("--delay-cycles", type=int, default=0, help="Hold delayed messages back by D messages")
    parser.add_argument("--duplicate-prob", type=float, default=0.0, help="Probability of duplicating an emitted message")
    parser.add_argument("--outlier-prob", type=float, default=0.0, help="Probability of injecting an s4=9999 outlier")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum messages")
    args = parser.parse_args()
    if args.input is None:
        args.input = str(ROOT / "data" / f"{args.dataset}_FD001.txt")
    if args.rate <= 0 or args.port < 1 or args.port > 65535:
        parser.error("--rate must be positive and --port must be 1..65535")
    for name in ("delay_prob", "duplicate_prob", "outlier_prob"):
        val = getattr(args, name)
        if not 0.0 <= val <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    if args.shuffle_window < 0 or args.delay_cycles < 0:
        parser.error("--shuffle-window and --delay-cycles must be >= 0")
    return args


if __name__ == "__main__":
    replay(parse_args())
