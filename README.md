<p align="center">
  <img src="frontend/public/brand/argus-x-logo.svg" alt="ARGUS-X — See Everything. Anticipate Failure." width="520" />
</p>

# ARGUS-X — Real-Time Turbofan RUL Prediction (NASA C-MAPSS FD001)

*See Everything. Anticipate Failure.* Local MQTT (TLS + ACL), Node-RED, Kafka KRaft, FastAPI, InfluxDB 2, Grafana, Evidently, MLflow, and a Three.js 3D scroll-story frontend — all in one `docker-compose.yml`.

## Quick Start (One Command)

1. Copy `.env.example` to `.env`, set credentials, and place the NASA C-MAPSS FD001 files in `data/`.
2. Run `.\scripts\demo.ps1` (generates local Mosquitto TLS certs if missing, starts all 9 Compose services, replays test engines with live `true_rul` / `sq_error` monitoring, verifies alerts, and runs a simulated drift replay).
3. Open:
   - **ARGUS-X 3D Frontend**: http://localhost:8000/ (legacy 2D cutaway at `/legacy`)
   - **Grafana Fleet Health**: http://localhost:3000/d/fleet-health
   - **Grafana Critical Engines**: http://localhost:3000/d/critical-engines
   - **MLflow Model Registry**: http://127.0.0.1:5000/
   - **Node-RED Edge Gateway**: http://localhost:1881/

## Où voir les alertes ?

1. Le panneau **Alertes actives** en haut du tableau de bord Grafana *Santé de la flotte* (`http://localhost:3000/d/fleet-health`).
2. **Grafana › Alerting › Alert rules** (`http://localhost:3000/alerting/list`).
3. Le webhook FastAPI `GET /alerts`, affiché en direct dans la scène 8 du frontend ARGUS-X.

Publish sample telemetry with `python -m simulator.replay_mqtt --engines 31 --rate 1 --limit 60`. The Grafana dashboard uses the last 30 minutes and refreshes every five seconds. For MQTT-to-Kafka routing, Node-RED subscribes to `turbofan/raw/+`, enforces per-sensor training bounds, and POSTs valid JSON to FastAPI's `/telemetry/publish` endpoint rather than running a separate bridge service. FastAPI then produces each event to Kafka topic `turbofan-telemetry` keyed by `engine_id`, and the rolling consumer records RUL and sensor data in InfluxDB.

```mermaid
flowchart LR
    A[FD001 replay] --> B[Mosquitto]
    B --> C[Node-RED]
    C --> D[FastAPI publisher]
    D --> E[Kafka KRaft]
    E --> F[Rolling consumer]
    F --> G[FastAPI inference]
    F --> H[InfluxDB]
    H --> I[Grafana]
    H --> J[Evidently]
    J --> K[Candidate training]
    K --> L[MLflow]
    L --> G
```

## Scores and evaluation

Generated from saved artifacts via `python -m evaluation.results_table`:

| Model | RUL Cap | Test RMSE | Test MAE | NASA Score | Overestimation % | Artifact |
|---|---:|---:|---:|---:|---:|---|
| XGBoost 5-fold ensemble (champion, `@production`) | 130 | 10.786 | 8.204 | 168.82 | 53.0% | `artifacts/reference_fd001/comparison.json` |
| LSTM v7 GPU 20-model ensemble (CV20, reported) | 130 | 11.811 | 9.037 | 220.51 | 54.0% | `artifacts/lstm_v7/official.json` |
| LSTM v7 GPU 4-seed full refit (also scored, R10) | 130 | 17.231 | 13.397 | 609.64 | 80.0% | `artifacts/lstm_v7/official.json` |
| Conv1D-BiLSTM-Attention 5-fold (archived v6) | 125 | 14.323 | 10.836 | 305.49 | 47.0% | `artifacts/lstm/metrics.json` |
| LSTM nested CPU-study candidate (8 epochs) | 125 | 15.644 | 11.637 | 319.03 | 28.0% | `artifacts/lstm_official/comparison.json` |
| Published ref: Li et al. (2018) Deep CNN *(unverified primary PDF)* | 125 | 12.610 | — | 273.70 | — | `artifacts/reference_fd001/comparison_table.md` |
| Published ref: Zheng et al. (2017) LSTM *(unverified primary PDF)* | 130 | 16.140 | — | 338.00 | — | `artifacts/reference_fd001/comparison_table.md` |

> **Protocol honesty (R10) & overestimation risk (R13):** During the initial E6 run, both the 20-model CV ensemble (`11.811` RMSE, `54.0%` overestimation) and the 4-seed full refit (`17.231` RMSE, bias `+9.01`, `80.0%` overestimation) were scored once; CV20 was reported because fixed-epoch full refitting without early stopping drifted far too optimistic. Future runs lock `reported_variant` in `protocol.json` before evaluation so only one variant is ever scored. In predictive maintenance, **late (optimistic / overestimating) predictions are the dangerous ones** because predicting more cycles than remain risks scheduling maintenance after catastrophic failure — which is why NASA PHM08 penalizes positive errors exponentially harder than early warnings (and why FastAPI classifies status conservatively from `rul_low`).

The official test was already known during this project. See `artifacts/lstm_official/` for per-engine predictions and `artifacts/lstm_study/` for the nested validation records, uncertainty intervals, configurations and plots. These generated artifacts are local and ignored by Git.

### Resource footprint (measured during full 100-engine replay + drift monitor)

All Compose images are pinned (`grafana/grafana:13.3.2`, `nodered/node-red:5.0.10`, `apache/kafka:3.9.0` with `KAFKA_HEAP_OPTS="-Xms512m -Xmx1g"`, `influxdb:2.7`, `ghcr.io/mlflow/mlflow:v3.18.0` with `--workers 1`, `eclipse-mosquitto:2`) and capped with per-service `mem_limit` totaling `7.75 GiB` (including `drift-monitor` at `768m`). Measured via `docker stats --no-stream` during a full 100-engine replay (`13,096` cycles via `scripts/replay_all.ps1`) with `drift-monitor` active: **3.63 GiB peak** (`mlflow` 1.48 GiB, `drift-monitor` 559 MiB, `kafka` 470 MiB, `fastapi` 453 MiB, `grafana` 396 MiB, `nodered` 166 MiB, `influxdb` 118 MiB, `consumer` 95 MiB, `mosquitto` 9.9 MiB) — well under the 10 GB budget (host WSL2 `MemTotal`: 9.71 GiB after setting `memory=10GB` in `.wslconfig`).

On five outer engine folds with ten synthetic cut points per engine, XGBoost achieved RMSE 11.798 and mean NASA penalty 2.188. The LSTM achieved 14.059 and 2.999. The LSTM minus XGBoost bootstrap interval for RMSE was 1.469–3.067 cycles. These validation scores use synthetic cuts and are separate from the official test sum. The LSTM study used a reduced CPU budget of eight epochs and staged experiments.

Run `python -m evaluation.compare_models --output-dir artifacts/reference_fd001` to reproduce the archived model comparison. Use `python -m ml.lstm.study` for the CPU study and `python -m ml.xgboost.challenger` for the XGBoost nested search. Both write to ignored local artifact folders and resume completed folds. Preserve previous results before starting a new study.

## Drift and recovery

The consumer retains 400 cycles per engine and saves acknowledged histories in `data/window_state.sqlite`. Duplicate cycles are ignored and delayed cycles within the retained horizon are ordered by physical cycle. Older events are dropped. Inference and InfluxDB write failures stop the consumer so Kafka can redeliver. The bounded history provides an EMA warmup for normal FD001 trajectories.

`monitoring/drift_demo.py` uses training engines 1–80 for fitting and 81–100 for evaluation. It injects a fixed shift into five sensors and records the candidate in MLflow. In the recorded experiment, shifted-data RMSE changed from 31.66 to 16.39 while clean-data RMSE changed from 16.33 to 16.63. The clean-data gate rejected promotion. The evidently report and decision are in `artifacts/drift_demo/`.

Grafana is provisioned from `infrastructure/grafana/`. MLflow and InfluxDB use Docker volumes. A full Compose restart test passed with volumes retained. The LSTM and XGBoost artifacts contain pickled scikit-learn objects created with version 1.9.1. The local test environment reported version 1.9.0, so use the recorded environment or retrain when reproducing the models.

The engine drawing is a schematic built in the project. Its compressor location is illustrative. The dashboard shows simulated C-MAPSS data and RUL predictions in cycles.

## Unified health status rule (§15.1)

Every component (FastAPI `/predict`, `/api/fleet`, `/api/maintenance-plan`, Kafka consumer InfluxDB tags, Grafana alerts/stats/tables, and the ARGUS-X frontend) shares one threshold file (`config/thresholds.json`) and one classifier (`ml/common/health.py:classify`):

- `predicted_rul < 20` → **CRITICAL** (code `2`, action: `inspect now`)
- `20 <= predicted_rul < 50` → **WARNING** (code `1`, action: `plan within N cycles`)
- `predicted_rul >= 50` → **NORMAL** (code `0`, action: `monitor`)

The ensemble interval (`rul_low`–`rul_high`) is displayed as an uncertainty band; when `rul_low` crosses a stricter threshold than `predicted_rul`, a separate flag (`à surveiller (incertitude)`) is attached without changing the primary `status`.

## Tests

Run `python -m pytest -q tests --disable-warnings` with the dependencies in `requirements.txt` and the Compose stack running. The integration suite skips restart checks by default. Set `RUN_DOCKER_RESTART_TESTS=1` to exercise service and stack restart while preserving volumes. See the two roadmaps in `documentation/` for the full experimental scope.
