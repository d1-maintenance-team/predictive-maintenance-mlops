"""Unit tests for A2 fault-injection replay and configurable LATE_HORIZON."""

from __future__ import annotations

from simulator.replay_mqtt import apply_fault_injections
from streaming.windowing import EngineRollingBuffer


def _make_msgs(engine_id: int, n: int) -> list[dict]:
    return [
        {
            "engine_id": engine_id,
            "cycle": c,
            "setting_1": 0.0,
            "setting_2": 0.0,
            "setting_3": 100.0,
            "sensors": {"s4": 1400.0 + c},
            "event_ts": 1000.0 + c,
        }
        for c in range(1, n + 1)
    ]


def test_fault_injections_are_deterministic_and_trigger_all_faults() -> None:
    msgs = _make_msgs(31, 80)
    ev1, stats1 = apply_fault_injections(
        msgs,
        seed=42,
        shuffle_window=4,
        delay_prob=0.15,
        delay_cycles=35,
        duplicate_prob=0.15,
        outlier_prob=0.10,
    )
    ev2, stats2 = apply_fault_injections(
        msgs,
        seed=42,
        shuffle_window=4,
        delay_prob=0.15,
        delay_cycles=35,
        duplicate_prob=0.15,
        outlier_prob=0.10,
    )
    assert stats1 == stats2
    assert [m["cycle"] for m, _ in ev1] == [m["cycle"] for m, _ in ev2]
    assert stats1["shuffled_blocks"] > 0
    assert stats1["delayed"] > 0
    assert stats1["duplicated"] > 0
    assert stats1["outliers"] > 0
    assert any(m["sensors"]["s4"] == 9999.0 for m, _ in ev1)


def test_engine_rolling_buffer_late_horizon_counts_all_hazards() -> None:
    buf = EngineRollingBuffer(window_size=6, ema_warmup=0, min_cycles_to_predict=3, late_horizon=5)
    for cyc in [1, 2, 3, 5, 4, 5, 6, 7, 9, 8, 2, 10]:
        buf.add({"engine_id": 31, "cycle": cyc, "s4": 1400.0 + cyc, "event_ts": 1000.0 + cyc}, now_ts=1100.0)
    assert buf.stats["out_of_order_fixed"] == 2
    assert buf.stats["duplicates_ignored"] == 1
    assert buf.stats["late_dropped"] == 1
