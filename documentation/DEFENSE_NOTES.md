# CycleLeft — Defense Notes (Project D1, NASA C-MAPSS FD001)

Team: Jihan Benzerkane & Maroua Arbouni · ENSAH TDIA2 2026/2027.
All numbers and architectural claims below come strictly from this repository's code and generated artifacts.

---

### 1. What problem does CycleLeft solve?
CycleLeft predicts the **Remaining Useful Life (RUL)** — in flight cycles — of turbofan engines suffering **High-Pressure Compressor (HPC) degradation** (NASA C-MAPSS FD001), in real time over a local IoT/MLOps pipeline, so maintenance happens before failure without premature overhaul.

### 2. Why is the entire cloud reproduced locally in one `docker-compose.yml`?
Per the course consignes, no paid cloud or credit card is allowed. One `docker-compose.yml` orchestrates all 9 open-source services (`mosquitto`, `nodered`, `kafka` in KRaft mode, `influxdb`, `grafana`, `mlflow`, `fastapi`, `consumer`, `drift-monitor`) with explicit `mem_limit` caps staying at **3.63 GiB peak RAM** during full 100-engine replay (well under the 10 GB budget on a 16 GB machine).

### 3. How is Mosquitto secured ("TLS et ACL")?
`infrastructure/mosquitto/mosquitto.conf` exposes a **TLS-only listener on port 8883** (`allow_anonymous false`) backed by a local CA + server certificate (`make_certs.sh`), a password file generated from `.env` at container startup, and per-user ACLs (`replay` writes `turbofan/raw/#`; `nodered` reads `turbofan/raw/#` and writes `turbofan/clean/#` + `turbofan/rejected/#`; `health` writes `health/check`). Verified by integration tests refusing anonymous, non-TLS, and cross-ACL publishes.

### 4. What does Node-RED validate at the edge?
`infrastructure/nodered/flows.json` validates schema, finite numbers, and per-sensor plausible ranges computed strictly from `train_FD001.txt` (`[min − range, max + range]`, i.e. 1× training range margin on each side via `compute_bounds.py`). This rejects impossible corrupt readings (e.g. `s4 = 9999`) with `0%` false rejection on both clean `test_FD001.txt` and `+2.5σ / +4σ` drifted streams so genuine drift still reaches Evidently.

### 5. Why Kafka in KRaft mode instead of ZooKeeper?
Kafka 3.9.0 runs in single-node **KRaft mode** (combined broker + controller, no ZooKeeper container), reducing memory footprint and operational complexity. Messages are keyed by `engine_id` across 3 partitions so each engine's stream stays partitioned consistently.

### 6. How do you solve the "order and delay of messages" challenge?
`streaming/windowing.py` (`EngineRollingBuffer`) buffers each `(dataset, engine_id)` indexed by **event-time `cycle`** (not arrival time). It deduplicates redeliveries (`duplicates_ignored`), reorders delayed in-window cycles (`out_of_order_fixed`), drops severely late events beyond `LATE_HORIZON` (`late_dropped`), and measures `event_lag_s`. `simulator/replay_mqtt.py` supports `--shuffle-window`, `--delay-prob`, `--duplicate-prob`, and `--outlier-prob` to demonstrate this live (documented in `documentation/ORDER_AND_DELAY.md`).

### 7. How do you prevent message loss if FastAPI or InfluxDB fails?
`streaming/consumer.py` uses `enable_auto_commit=False` (manual at-least-once commits). It checkpoints per-engine rolling histories into SQLite and commits the Kafka offset **only after** FastAPI inference and InfluxDB synchronous writes succeed.

### 8. How do you handle normalization per operating regime?
`ml/common/preprocessing.py` (`RegimeNormalizer`) clusters `setting_1..3` via K-Means and fits one scaler per operating regime strictly on training engines inside each CV fold (zero leakage). FD001 has a single operating regime (`k=1`), while the same code supports multi-regime subsets FD002/FD004 (`k=6`).

### 9. Why did we drop 7 of the 21 C-MAPSS sensors?
In FD001, sensors `s1, s5, s6, s10, s16, s18, s19` are constant or near-constant across the entire dataset (zero variance / no degradation signal). Dropping them leaves the **14 informative sensors** (`USEFUL_SENSORS`).

### 10. Why piecewise-linear RUL capping (125 vs 130)?
Early in an engine's life, sensors show no measurable wear; predicting exact RUL of 300+ cycles is ill-posed. Capping training targets (`130` for our XGBoost champion, `125–135` searched on CV for LSTM v7) focuses learning on the degradation phase. Official test evaluation always scores against the **uncapped** truth in `RUL_FD001.txt`, and every model's cap is reported transparently.

### 11. Why did XGBoost outperform the LSTM on FD001, and what happened in LSTM v7?
FD001 has only **100 training engines**. Once temporal dynamics (rolling means, slopes, deltas, EMAs) are engineered into tabular features, gradient-boosted trees (5-fold XGBoost ensemble, official RMSE `10.79`, NASA `168.8`, `53.0%` overestimation) excel on small tabular datasets. Our GPU-trained LSTM v7 (Workstream E, 60-trial Optuna + 5-fold outer CV) closed most of the gap: both the 20-model CV ensemble (`11.81` RMSE, `220.5` NASA, `54.0%` overestimation) and a 4-seed full-data refit (`17.23` RMSE, bias `+9.01`, `80.0%` overestimation) were scored once; CV20 is reported because refitting without early stopping ran far too optimistic, and future runs lock a single `reported_variant` in `protocol.json` beforehand. Late (optimistic) predictions are the dangerous failure mode in maintenance because they risk missing a failure; FastAPI therefore uses the lower uncertainty bound `rul_low` to classify health status.

### 12. How are models versioned and served without mismatch?
Both models are logged in MLflow (`http://localhost:5000`). The single registered champion `fd001_rul_champion` carries alias `@production` with all fold weights, normalizers, and metadata bundled as pyfunc artifacts. FastAPI loads `models:/fd001_rul_champion@production` at startup and exposes `source`, `registered_model`, `version`, and `alias` in `/health`.

### 13. How does Evidently drift detection avoid false alarms?
Comparing truncated test prefixes against full run-to-failure training trajectories with KS p-values caused 14/14 false alarms. `monitoring/drift_calibration.py` builds a truncated-prefix `data/reference_live_like.csv` strictly from `train_FD001.txt` and calibrates Evidently's normed `wasserstein` distance (`threshold=0.8`, `drift_share_threshold=0.3`) on clean-vs-clean training windows → **0/20** false alarms on clean test windows and **20/20** detections on `+2.5σ` drift.

### 14. How does the automated retraining safety gate work?
`drift-monitor` runs periodically, logs drift metrics to InfluxDB, and triggers `monitoring/retrain_pipeline.py` when `dataset_drift == 1`. The pipeline retrains the active `@production` model family on drift-augmented training engines, logs the candidate to MLflow, and promotes `@production` + calls `POST /reload` **only if** the candidate beats the champion on held-out validation engines under both clean and drifted conditions.

### 15. How are thresholds, uncertainty, explanations, and alerts unified?
`RUL_CRITICAL=20` and `RUL_WARNING=50` are defined once in `.env` and shared by FastAPI, Grafana dashboards/alerts, `GET /api/maintenance-plan`, and the CycleLeft 3D frontend. FastAPI computes ensemble uncertainty (`rul_low` / `rul_high` = mean ± 1.645σ), classifies status conservatively from `rul_low`, optionally returns top-3 sensor TreeSHAP factors (`POST /predict?explain=true`), and receives live Grafana critical alerts at `POST /alerts`.
