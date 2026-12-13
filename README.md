# FD001 predictive maintenance

Local MQTT, Node-RED, Kafka KRaft, FastAPI, InfluxDB, Grafana and MLflow pipeline for remaining useful life in cycles.

## Start

Copy `.env.example` to `.env` and set the three password/token values. Place the NASA FD001 files in `data/` and the XGBoost bundle in `models/xgboost/final_ensemble/`. The bundle contains all five models, matching normalizers and metadata. These files are ignored by Git. The local MLflow registry also holds an XGBoost version.

Run `docker compose up -d --build --wait`. Open http://localhost:8000 for the engine cutaway and use the wheel, trackpad, slider or keyboard to reach the high-pressure compressor. Select an engine and open Grafana. Credentials are stored in the local `.env`. The API health endpoint reports the loaded model and version.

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
| XGBoost 5-fold ensemble (champion) | 130 | 10.786 | 8.204 | 168.82 | 53.0% | `artifacts/reference_fd001/comparison.json` |
| Conv1D-BiLSTM-Attention 5-fold (archived v6) | 125 | 14.323 | 10.836 | 305.49 | 47.0% | `artifacts/lstm/metrics.json` |
| LSTM nested CPU-study candidate (8 epochs) | 125 | 15.644 | 11.637 | 319.03 | 28.0% | `artifacts/lstm_official/comparison.json` |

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

## Tests

Run `python -m pytest -q tests --disable-warnings` with the dependencies in `requirements.txt` and the Compose stack running. The integration suite skips restart checks by default. Set `RUN_DOCKER_RESTART_TESTS=1` to exercise service and stack restart while preserving volumes. See the two roadmaps in `documentation/` for the full experimental scope.
