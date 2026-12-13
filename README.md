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

The existing five-member XGBoost bundle scored RMSE 10.786 cycles and NASA score 168.821 on the official FD001 test using outputs clipped to 0–130. The archived LSTM scored 14.323 and 305.490. A new CPU-budgeted LSTM candidate scored 15.644 and 319.030. The official test was already known during this project. See `artifacts/lstm_official/` for per-engine predictions and `artifacts/lstm_study/` for the nested validation records, uncertainty intervals, configurations and plots. These generated artifacts are local and ignored by Git.

On five outer engine folds with ten synthetic cut points per engine, XGBoost achieved RMSE 11.798 and mean NASA penalty 2.188. The LSTM achieved 14.059 and 2.999. The LSTM minus XGBoost bootstrap interval for RMSE was 1.469–3.067 cycles. These validation scores use synthetic cuts and are separate from the official test sum. The LSTM study used a reduced CPU budget of eight epochs and staged experiments.

Run `python -m evaluation.compare_models --output-dir artifacts/reference_fd001` to reproduce the archived model comparison. Use `python -m ml.lstm.study` for the CPU study and `python -m ml.xgboost.challenger` for the XGBoost nested search. Both write to ignored local artifact folders and resume completed folds. Preserve previous results before starting a new study.

## Drift and recovery

The consumer retains 400 cycles per engine and saves acknowledged histories in `data/window_state.sqlite`. Duplicate cycles are ignored and delayed cycles within the retained horizon are ordered by physical cycle. Older events are dropped. Inference and InfluxDB write failures stop the consumer so Kafka can redeliver. The bounded history provides an EMA warmup for normal FD001 trajectories.

`monitoring/drift_demo.py` uses training engines 1–80 for fitting and 81–100 for evaluation. It injects a fixed shift into five sensors and records the candidate in MLflow. In the recorded experiment, shifted-data RMSE changed from 31.66 to 16.39 while clean-data RMSE changed from 16.33 to 16.63. The clean-data gate rejected promotion. The evidently report and decision are in `artifacts/drift_demo/`.

Grafana is provisioned from `infrastructure/grafana/`. MLflow and InfluxDB use Docker volumes. A full Compose restart test passed with volumes retained. The LSTM and XGBoost artifacts contain pickled scikit-learn objects created with version 1.9.1. The local test environment reported version 1.9.0, so use the recorded environment or retrain when reproducing the models.

The engine drawing is a schematic built in the project. Its compressor location is illustrative. The dashboard shows simulated C-MAPSS data and RUL predictions in cycles.

## Tests

Run `python -m pytest -q tests --disable-warnings` with the dependencies in `requirements.txt` and the Compose stack running. The integration suite skips restart checks by default. Set `RUN_DOCKER_RESTART_TESTS=1` to exercise service and stack restart while preserving volumes. See the two roadmaps in `documentation/` for the full experimental scope.
