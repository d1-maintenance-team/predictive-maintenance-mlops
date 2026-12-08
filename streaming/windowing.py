"""Per-engine event-time rolling buffer solving out-of-order and delayed Kafka messages."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any


@dataclass
class BufferUpdate:
    ready: bool
    engine_id: int
    cycle: int
    arrived_cycle: int
    window: list[dict[str, Any]] | None
    dropped_late: bool = False
    is_duplicate: bool = False
    out_of_order_fixed: bool = False
    event_lag_s: float = 0.0


class EngineRollingBuffer:
    """Maintains an event-time ordered sliding window per engine_id.

    Handles all three real-time streaming hazards:
    1. Out-of-order arrival (e.g., cycle 42 arriving after cycle 43) -> sorted by event-time `cycle`.
    2. Duplicate deliveries (Kafka at-least-once retries) -> deduplicated by `cycle` key.
    3. Severely delayed messages (`cycle <= max_cycle - window_size`) -> dropped and counted.
    4. Keeps `ema_warmup` extra historical cycles so causal EMA(25) in FastAPI matches offline training.
    """

    def __init__(self, window_size: int = 40, ema_warmup: int = 25):
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = window_size
        self.max_keep = window_size + max(0, ema_warmup)
        self._store: dict[int, dict[int, dict[str, Any]]] = {}
        self._max_cycle: dict[int, int] = {}
        self.stats = {
            "received": 0,
            "windows_emitted": 0,
            "late_dropped": 0,
            "duplicates_ignored": 0,
            "out_of_order_fixed": 0,
        }

    @staticmethod
    def _flatten_event(msg: dict[str, Any]) -> dict[str, Any]:
        """Accept either nested `{'sensors': {'s2': ...}}` or flat `{'s2': ...}` payloads."""
        row: dict[str, Any] = {
            "cycle": int(msg["cycle"]),
            "setting_1": float(msg.get("setting_1", 0.0)),
            "setting_2": float(msg.get("setting_2", 0.0)),
            "setting_3": float(msg.get("setting_3", 100.0)),
        }
        sensors = msg.get("sensors")
        if isinstance(sensors, dict):
            for k, v in sensors.items():
                row[k] = float(v)
        else:
            for k, v in msg.items():
                if k.startswith("s") and k[1:].isdigit():
                    row[k] = float(v)
        return row

    def add(self, msg: dict[str, Any], now_ts: float | None = None) -> BufferUpdate:
        self.stats["received"] += 1
        eid = int(msg["engine_id"])
        cyc = int(msg["cycle"])
        now = time.time() if now_ts is None else now_ts
        event_ts = float(msg.get("event_ts", now))
        lag_s = max(0.0, round(now - event_ts, 3))

        buf = self._store.setdefault(eid, {})
        cur_max = self._max_cycle.get(eid, 0)

        # 1. Drop severely late events outside the active window
        if cur_max > 0 and cyc <= cur_max - self.window_size:
            self.stats["late_dropped"] += 1
            return BufferUpdate(
                ready=False,
                engine_id=eid,
                cycle=cur_max,
                arrived_cycle=cyc,
                window=None,
                dropped_late=True,
                event_lag_s=lag_s,
            )

        # 2. Ignore duplicate deliveries of an already-seen cycle
        if cyc in buf:
            self.stats["duplicates_ignored"] += 1
            return BufferUpdate(
                ready=False,
                engine_id=eid,
                cycle=cur_max,
                arrived_cycle=cyc,
                window=None,
                is_duplicate=True,
                event_lag_s=lag_s,
            )

        # 3. Track out-of-order arrivals that are still inside the active window
        out_of_order = cur_max > 0 and cyc < cur_max
        if out_of_order:
            self.stats["out_of_order_fixed"] += 1

        buf[cyc] = self._flatten_event(msg)
        self._max_cycle[eid] = max(cur_max, cyc)

        # 4. Keep up to `max_keep` cycles sorted by event-time `cycle` (window + EMA warm-up)
        recent_cycles = sorted(buf.keys())[-self.max_keep :]
        self._store[eid] = {c: buf[c] for c in recent_cycles}

        if len(recent_cycles) >= self.window_size:
            self.stats["windows_emitted"] += 1
            ordered_window = [self._store[eid][c] for c in recent_cycles]
            return BufferUpdate(
                ready=True,
                engine_id=eid,
                cycle=recent_cycles[-1],
                arrived_cycle=cyc,
                window=ordered_window,
                out_of_order_fixed=out_of_order,
                event_lag_s=lag_s,
            )

        return BufferUpdate(
            ready=False,
            engine_id=eid,
            cycle=cyc,
            arrived_cycle=cyc,
            window=None,
            out_of_order_fixed=out_of_order,
            event_lag_s=lag_s,
        )
