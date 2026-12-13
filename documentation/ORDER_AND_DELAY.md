# Order and Delay Handling (`EngineRollingBuffer`)

This trace is generated directly from `streaming/windowing.py::EngineRollingBuffer` with `window_size=6`, `ema_warmup=0`, `min_cycles_to_predict=3`, and `late_horizon=5` (in production, defaults are `window_size=40`, `ema_warmup=360`, `min_cycles_to_predict=5`, `LATE_HORIZON=400`, configurable via the `LATE_HORIZON` environment variable).

## Real Buffer Trace (Engine 31)

| Step | Arrival | Action | Sorted Buffer (cycles) | Window Emitted? |
| ---: | :--- | :--- | :--- | :--- |
| 1 | cycle 1 | in_order_accepted | `[1]` | No |
| 2 | cycle 2 | in_order_accepted | `[1, 2]` | No |
| 3 | cycle 3 | in_order_accepted | `[1, 2, 3]` | Yes (padded) |
| 4 | cycle 5 | in_order_accepted | `[1, 2, 3, 5]` | Yes (padded) |
| 5 | cycle 4 | out_of_order_fixed (inserted in event-time order) | `[1, 2, 3, 4, 5]` | Yes (padded) |
| 6 | cycle 5 | duplicates_ignored (already in buffer) | `[1, 2, 3, 4, 5]` | No |
| 7 | cycle 6 | in_order_accepted | `[1, 2, 3, 4, 5, 6]` | Yes (full) |
| 8 | cycle 7 | in_order_accepted | `[2, 3, 4, 5, 6, 7]` | Yes (full) |
| 9 | cycle 9 | in_order_accepted | `[3, 4, 5, 6, 7, 9]` | Yes (full) |
| 10 | cycle 8 | out_of_order_fixed (inserted in event-time order) | `[4, 5, 6, 7, 8, 9]` | Yes (full) |
| 11 | cycle 2 | late_dropped (`cycle <= max_cycle - late_horizon`) | `[4, 5, 6, 7, 8, 9]` | No |
| 12 | cycle 10 | in_order_accepted | `[5, 6, 7, 8, 9, 10]` | Yes (full) |

## Final Buffer Counters

- `received`: `12`
- `windows_emitted`: `8` (`padded_windows_emitted`: `3`)
- `out_of_order_fixed`: `2`
- `duplicates_ignored`: `1`
- `late_dropped`: `1`

## Fault-Injection Replay Command (Live Demo)

```powershell
# Temporarily set LATE_HORIZON=30 on consumer to trigger late drops during short demos
$env:LATE_HORIZON="30"; docker compose up -d consumer
.\.venv\Scripts\python.exe -m simulator.replay_mqtt --engines 3,4,5 --rate 25 --seed 42 --shuffle-window 4 --delay-prob 0.12 --delay-cycles 35 --duplicate-prob 0.10 --outlier-prob 0.08 --limit 180
```
