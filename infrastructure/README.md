# D1 Predictive Maintenance — Infrastructure Guide

This directory contains the consolidated Docker Compose configuration artifacts for the Industrial Predictive Maintenance MLOps platform, orchestrated by the root [docker-compose.yml](../docker-compose.yml).

## 1. Infrastructure Architecture

```text
MQTT Replay / Sensors
   │  (TLS 1.3 + auth — Host: localhost:${MOSQUITTO_TLS_PORT:-8883} -> Container: mosquitto:8883)
   ▼
Eclipse Mosquitto 2 (d1-pm-mosquitto)  [TLS-only port 8883, allow_anonymous false, per-role ACLs]
   │  topic: turbofan/raw/<engine_id>
   ▼
Node-RED (d1-pm-nodered)  [Host: ${NODERED_PORT:-1881}]
   │  Validates JSON schema, finite values, and per-sensor 1x-range training bounds
   │  POST http://fastapi:8000/telemetry/publish
   ▼
FastAPI Producer Bridge & Inference API (d1-pm-fastapi)  [Host: ${FASTAPI_PORT:-8000}]
   │  Publishes keyed JSON (key = engine_id) to Kafka topic turbofan-telemetry
   ▼
Apache Kafka 3.9.0 KRaft (d1-pm-kafka)  [Internal: kafka:29092 | Host: ${KAFKA_PORT:-9092}]
   │
   ▼
Streaming Consumer (d1-pm-consumer)
   │  Event-time per-engine rolling buffer (out-of-order & deduplication handling)
   │  POST http://fastapi:8000/predict  ->  Writes measurement engine_health
   ▼
InfluxDB 2.7 (d1-pm-influxdb)  [Org: predictive-maintenance | Bucket: engine-metrics | Host: ${INFLUX_PORT:-8086}]
   │
   ▼
Grafana (d1-pm-grafana)  [Host: ${GRAFANA_PORT:-3000}]
   Provisioned Flux datasource, D1 FD001 overview dashboard, and critical RUL (<25) alert

MLflow Tracking & Registry Server (d1-pm-mlflow)  [Host: ${MLFLOW_PORT:-5000}]
   SQLite backend store + local artifact store for experiment tracking and model registry
```

### Node-RED -> Kafka Architecture Decision

Stock `nodered/node-red:latest` does not ship with a built-in Kafka producer node. Rather than maintaining a custom Node-RED image with third-party `node-red-contrib-kafka*` npm packages and native dependencies, the validated [Node-RED flow](nodered/flows.json) uses built-in nodes (`mqtt in` -> `json` -> `function` -> `http request` with `senderr: true`) to validate incoming JSON and forward accepted events to FastAPI's `/telemetry/publish` endpoint. FastAPI enforces Pydantic schema validation and sends synchronously acknowledged, `engine_id`-keyed messages to Kafka. Startup readiness is enforced via `depends_on` (`mosquitto: service_healthy`, `fastapi: service_healthy`).

### Directory Layout

- `infrastructure/mosquitto/mosquitto.conf` — Mosquitto TLS-only (`8883`) broker config (UTF-8 without BOM, LF, `allow_anonymous false`, `password_file`, `acl_file`, persistence enabled)
- `infrastructure/mosquitto/acl.conf` — Per-role topic ACLs (`replay`: write `turbofan/raw/#`; `nodered`: read `turbofan/raw/#`, write `turbofan/clean/#` and `turbofan/rejected/#`; `health`: write `health/check`)
- `infrastructure/mosquitto/make_certs.sh` — OpenSSL script generating local CA + server certificate (`SAN: mosquitto, localhost, 127.0.0.1`) into gitignored `infrastructure/mosquitto/certs/`
- `infrastructure/mosquitto/entrypoint.sh` — Generates `/mosquitto/data/passwd` from `.env` secrets via `mosquitto_passwd -b` at container start
- `infrastructure/nodered/flows.json` & `flows_cred.json` — Exportable Node-RED MQTT-to-Kafka validation flow (TLS `mqtts://mosquitto:8883` + env-backed credentials)
- `infrastructure/nodered/compute_bounds.py` — Computes per-sensor `[min - range, max + range]` bounds strictly from `data/train_FD001.txt`
- `infrastructure/grafana/provisioning/datasources/influxdb.yml` — Flux datasource wired via `.env`
- `infrastructure/grafana/provisioning/dashboards/` — Dashboard provider and `fd001-overview.json`
- `infrastructure/grafana/provisioning/alerting/rul-critical.yml` — Critical RUL `< 25` alert rule

## 2. Prerequisites

- Windows 10/11 with Docker Desktop (WSL2 backend) and `docker compose` v2+
- Python 3.11+ (tested on Python 3.14.3) with dependencies from `requirements.txt`:
  ```powershell
  python -m pip install -r requirements.txt
  ```

## 3. Environment Configuration

Copy `.env.example` to `.env` in `C:\d1-predictive-maintenance` and set strong random credentials (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

Key variables:
- `INFLUX_ORG=predictive-maintenance`
- `INFLUX_BUCKET=engine-metrics`
- `INFLUX_ADMIN_PASSWORD` / `INFLUX_TOKEN` / `GRAFANA_ADMIN_PASSWORD` — replace all `CHANGE_ME_*` placeholders
- Mosquitto TLS & per-role ACL credentials (generate local certs once via `bash infrastructure/mosquitto/make_certs.sh`):
  - `MOSQUITTO_TLS_PORT=8883` and `MQTT_PORT=8883`
  - `MQTT_TLS=true` and `MQTT_CAFILE=infrastructure/mosquitto/certs/ca.crt`
  - `MQTT_REPLAY_USER=replay` / `MQTT_REPLAY_PASS` (write `turbofan/raw/#`)
  - `MQTT_NODERED_USER=nodered` / `MQTT_NODERED_PASS` (read `turbofan/raw/#`, write `turbofan/clean/#` and `turbofan/rejected/#`)
  - `MQTT_HEALTH_PASS` (user `health`, write `health/check`)
- Host ports:
  - `MOSQUITTO_TLS_PORT=8883`
  - `NODERED_PORT=1881`
  - `KAFKA_PORT=9092`
  - `INFLUX_PORT=8086`
  - `GRAFANA_PORT=3000`
  - `MLFLOW_PORT=5000`
  - `FASTAPI_PORT=8000`
- `MODEL_BACKEND=xgboost` (uses `models/xgboost/final_ensemble`; set `lstm` when LSTM artifacts or MLflow `@production` are present)

> **Security note**: If running alongside an older local `C:\d1-infrastructure` stack whose `docker-compose.yml` held plaintext dev credentials, keep `.env` out of Git and rotate any reused tokens/passwords before sharing or deploying.

## 4. Starting the Infrastructure

From `C:\d1-predictive-maintenance`:

```powershell
docker compose config --quiet
docker compose up -d --build
docker compose ps
```

If Windows Docker BuildKit hits a TLS certificate error (`x509: certificate signed by unknown authority`) fetching base image metadata, pull the base image via the classic daemon and build with BuildKit disabled:

```powershell
docker pull python:3.11-slim
$env:DOCKER_BUILDKIT=0; $env:COMPOSE_DOCKER_CLI_BUILD=0
docker compose build
docker compose up -d
```

Wait until `mosquitto`, `kafka`, `influxdb`, `grafana`, `mlflow`, `fastapi`, and `nodered` all report `healthy`.

## 5. Stopping the Infrastructure

Stop containers while **preserving all persistent volumes and data**:

```powershell
docker compose down
```

Only add `-v` if you intentionally want to wipe all local volumes (`mosquitto_data`, `nodered_data`, `kafka_data`, `influxdb_data`, `influxdb_config`, `grafana_data`, `mlflow_data`).

## 6. Viewing Service Logs

```powershell
docker compose logs -f --tail=100
docker compose logs -f fastapi consumer nodered
```

## 7. Accessing Service Interfaces

| Service | Container | Internal Address | Default Host URL / Port |
|---|---|---|---|
| Mosquitto MQTT (TLS) | `d1-pm-mosquitto` | `mqtts://mosquitto:8883` | `localhost:${MOSQUITTO_TLS_PORT:-8883}` |
| Node-RED | `d1-pm-nodered` | `nodered:1880` | `http://localhost:${NODERED_PORT:-1881}` |
| Kafka KRaft | `d1-pm-kafka` | `kafka:29092` | `localhost:${KAFKA_PORT:-9092}` |
| InfluxDB 2.7 | `d1-pm-influxdb` | `influxdb:8086` | `http://localhost:${INFLUX_PORT:-8086}` |
| Grafana | `d1-pm-grafana` | `grafana:3000` | `http://localhost:${GRAFANA_PORT:-3000}` |
| MLflow | `d1-pm-mlflow` | `mlflow:5000` | `http://localhost:${MLFLOW_PORT:-5000}` |
| FastAPI | `d1-pm-fastapi` | `fastapi:8000` | `http://localhost:${FASTAPI_PORT:-8000}` |

## 8. Running Connectivity & Integration Tests

Run Tests 1–5 against the running stack (setting `NO_PROXY` ensures Windows host clients bypass any local proxy for `localhost`/`127.0.0.1`):

```powershell
$env:NO_PROXY='localhost,127.0.0.1'; $env:no_proxy='localhost,127.0.0.1'
python -m pytest tests/test_infrastructure_integration.py -v
```

Run the full Tests 1–7 suite including individual service restarts and full `docker compose down` / `up -d` persistence recovery:

```powershell
$env:NO_PROXY='localhost,127.0.0.1'; $env:no_proxy='localhost,127.0.0.1'
$env:RUN_DOCKER_RESTART_TESTS='1'
python -m pytest tests/test_infrastructure_integration.py -v
```

Replay FD001 telemetry into MQTT to observe live predictions in Grafana:

```powershell
python -m simulator.replay_mqtt --engines 31 --rate 5
```

## 9. Persistent Storage

Compose creates project-scoped named volumes under project `d1-predictive-maintenance` (isolated from any legacy `d1-infrastructure_*` volumes):
- `d1-predictive-maintenance_mosquitto_data` (`/mosquitto/data`)
- `d1-predictive-maintenance_nodered_data` (`/data`)
- `d1-predictive-maintenance_kafka_data` (`/var/lib/kafka/data`)
- `d1-predictive-maintenance_influxdb_data` (`/var/lib/influxdb2`)
- `d1-predictive-maintenance_influxdb_config` (`/etc/influxdb2`)
- `d1-predictive-maintenance_grafana_data` (`/var/lib/grafana`)
- `d1-predictive-maintenance_mlflow_data` (`/mlflow`)

## 10. Troubleshooting Common Problems

- **Port already in use on Windows**: Check `netstat -ano | findstr :<PORT>` and adjust `MOSQUITTO_TLS_PORT`, `NODERED_PORT`, `KAFKA_PORT`, `INFLUX_PORT`, `GRAFANA_PORT`, `MLFLOW_PORT`, or `FASTAPI_PORT` (plus matching `*_URL` / `KAFKA_BOOTSTRAP` / `MQTT_PORT`) in `.env`.
- **Mosquitto exit code 3 (`Unknown configuration variable 'listener'`)**: Caused by a UTF-8 BOM at byte 0 of `mosquitto.conf`. Ensure the file is saved as UTF-8 **without** BOM and LF line endings.
- **HTTP 400/403 calling `localhost`/`127.0.0.1` from Python**: Set `NO_PROXY=localhost,127.0.0.1` so `requests`, `mlflow`, and `influxdb-client` do not route loopback calls through an `HTTP_PROXY`.
- **Cold-start healthcheck timeouts**: `mlflow` (initial SQLite/Alembic setup) and `fastapi` (importing PyTorch/XGBoost) can take 45–90s on first start; Compose healthchecks configure `start_period: 60s` and `90s` respectively.
- **Kafka healthcheck hanging**: Internal readiness checks target `127.0.0.1:29092` (the `PLAINTEXT` internal listener opened once Kafka KRaft transitions to `STARTED`) rather than spawning a heavy JVM AdminClient against the `EXTERNAL` listener.
