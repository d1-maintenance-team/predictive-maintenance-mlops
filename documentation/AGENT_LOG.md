# Agent Execution Log — D1 Predictive Maintenance

Branch: `feature/final-polish` (branched from `feature/xgboost-model` snapshot `7a19802`).

## Baseline (§0.5 & §0.7)

- **Git snapshot:** `7a19802` (`chore: snapshot before agent plan`) on `feature/xgboost-model`, checked out `feature/final-polish`.
- **Docker Compose stack:** All 8 services up (`mosquitto`, `nodered`, `kafka`, `influxdb`, `grafana`, `mlflow`, `fastapi` healthy; `consumer` running).
- **Baseline test check:** `pytest -q tests/test_infrastructure_integration.py tests/test_drift_detection.py tests/test_fd001_study.py` → `9 passed, 1 skipped` (47.57s; skipped = opt-in `RUN_DOCKER_RESTART_TESTS`).

## A1 — Node-RED Real Validation Gate

- **Created:** `infrastructure/nodered/compute_bounds.py` (reads `data/train_FD001.txt` only; computes `[min - 0.1*(max-min), max + 0.1*(max-min)]` for all 14 `USEFUL_SENSORS`).
- **Updated:** `infrastructure/nodered/flows.json` (`Validate schema and sensor bounds` now enforces per-sensor `BOUNDS`, calls `node.warn(...)` with reason, and routes rejections to `Rejected telemetry`).
- **Updated:** `tests/test_infrastructure_integration.py` (`test_02_nodered_validation_and_kafka_delivery` publishes `s4=9999.0` and asserts zero Kafka records and zero InfluxDB points for the rejected engine while a valid message flows through).
- **Accept check:** `docker compose restart nodered` + `pytest -q tests/test_infrastructure_integration.py -k test_02` → `1 passed` (9.48s). Node-RED logs confirmed `[warn] [function:Validate schema and sensor bounds] Rejected telemetry (engine=990942, cycle=2): sensor s4=9999 outside training bounds [1376.326, 1447.414]`.
