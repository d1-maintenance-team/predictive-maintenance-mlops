"""Per-engine event-time rolling buffer solving out-of-order, delayed, and early-cycle Kafka messages."""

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
    is_padded: bool = False
    dropped_late: bool = False
    is_duplicate: bool = False
    out_of_order_fixed: bool = False
    event_lag_s: float = 0.0


class EngineRollingBuffer:
    """Maintains an event-time ordered sliding window per engine_id.

    Handles real-time streaming hazards:
    1. Out-of-order arrival (e.g., cycle 42 arriving after cycle 43) -> sorted by event-time `cycle`.
    2. Duplicate deliveries (Kafka at-least-once retries) -> deduplicated by `cycle` key.
    3. Severely delayed messages (`cycle <= max_cycle - max_keep`) -> dropped and counted consistently.
    4. Keeps full engine history up to `ema_warmup` cycles (default 360) so causal EMA(25) matches training from cycle 1.
    5. Early-cycle predictions (`min_cycles_to_predict`, default 5): emits padded predictions during cycles 5..39
       so Grafana shows live health immediately instead of staying blank for the first 39 cycles.
    """

    def __init__(
        self,
        window_size: int = 40,
        ema_warmup: int = 360,
        min_cycles_to_predict: int | None = None,
        late_horizon: int | None = None,
    ):
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = window_size
        self.max_keep = window_size + max(0, ema_warmup)
        self.late_horizon = self.max_keep if late_horizon is None else max(1, int(late_horizon))
        self.min_cycles_to_predict = window_size if min_cycles_to_predict is None else max(1, min_cycles_to_predict)
        self._store: dict[int, dict[int, dict[str, Any]]] = {}
        self._max_cycle: dict[int, int] = {}
        self.stats = {
            "received": 0,
            "windows_emitted": 0,
            "padded_windows_emitted": 0,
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

    def history(self, engine_id: int) -> list[dict[str, Any]]:
        return list(self._store.get(engine_id, {}).values())

    def restore(self, engine_id: int, rows: list[dict[str, Any]]) -> None:
        retained = sorted(rows, key=lambda row: row["cycle"])[-self.max_keep:]
        if retained:
            self._store[engine_id] = {int(row["cycle"]): row for row in retained}
            self._max_cycle[engine_id] = int(retained[-1]["cycle"])

    def add(self, msg: dict[str, Any], now_ts: float | None = None) -> BufferUpdate:
        self.stats["received"] += 1
        eid = int(msg["engine_id"])
        cyc = int(msg["cycle"])
        now = time.time() if now_ts is None else now_ts
        event_ts = float(msg.get("event_ts", now))
        lag_s = max(0.0, round(now - event_ts, 3))

        buf = self._store.setdefault(eid, {})
        cur_max = self._max_cycle.get(eid, 0)

        # 1. Drop severely late events outside the configured late horizon (default `max_keep`)
        if cur_max > 0 and cyc <= cur_max - self.late_horizon:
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

        # 3. Track out-of-order arrivals inside the retained window
        out_of_order = cur_max > 0 and cyc < cur_max
        if out_of_order:
            self.stats["out_of_order_fixed"] += 1

        buf[cyc] = self._flatten_event(msg)
        self._max_cycle[eid] = max(cur_max, cyc)

        # 4. Retain up to `max_keep` cycles sorted by event-time `cycle` (full trajectory EMA match)
        recent_cycles = sorted(buf.keys())[-self.max_keep :]
        self._store[eid] = {c: buf[c] for c in recent_cycles}

        if len(recent_cycles) >= self.min_cycles_to_predict:
            is_padded = len(recent_cycles) < self.window_size
            self.stats["windows_emitted"] += 1
            if is_padded:
                self.stats["padded_windows_emitted"] += 1
            ordered_window = [self._store[eid][c] for c in recent_cycles]
            return BufferUpdate(
                ready=True,
                engine_id=eid,
                cycle=recent_cycles[-1],
                arrived_cycle=cyc,
                window=ordered_window,
                is_padded=is_padded,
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
