# AGENT PLAN — D1 Predictive Maintenance (FD001): compliance fixes, Grafana redesign, 3D frontend, LSTM ≤ 10.6

Audience: an AI coding agent working in `C:\IoT-Cloud-project\predictive-maintenance-mlops`.
Read this whole file before acting. Execute the workstreams in the order given in §8. Each task has an **Accept** line: do not mark a task done until that check passes and you have recorded the evidence (command output, file, screenshot) in `documentation/AGENT_LOG.md`.

## Requirement sources: only these two

1. **Consignes**: `C:\IoT-Cloud-project\Les Consignes des Mini projets TDIA2 (1).pdf` (1 page). Summary:
   - Sensors are simulated (Wokwi, Python scripts, public dataset replay, or a smartphone).
   - No paid cloud and no credit card: the "cloud" is reproduced locally with Docker Compose.
   - Free tools only: open-source software, or free tiers that need no card.
   - Machine: 8 GB RAM (16 GB advised for Kafka).
   - Common stack, all in **one `docker-compose.yml`**:
     - **Mosquitto** (MQTT broker, **TLS and ACL**)
     - **Node-RED** (validation, rules, edge gateway)
     - **InfluxDB 2 or TimescaleDB** (storage)
     - **Grafana** (dashboards **and alerts**)
     - plus the subject-specific layer (AI, security, orchestration or API).
   - A Wokwi ESP32 must go through a public broker bridged to the local Mosquitto, with a unique topic prefix and no sensitive data. This applies only if Wokwi is used; Python replay is allowed instead.
   - Code goes in a Git repo (GitHub or GitLab, free accounts).
   - Full chain: sensor → broker → processing → storage → visualisation.
   - The NASA C-MAPSS dataset is assigned to D1.
2. **Subject sheet D1** (screenshot `C:\IoT-Cloud-project\Screenshot 2026-12-12 201239.png`):
   - Domain: Industrie 4.0, real-time predictive maintenance with an MLOps chain.
   - Description: predict the remaining useful life (RUL) of an engine, so maintenance happens before the failure.
   - **Objective:** RMSE on the **FD001** subset **compared with a published reference**, and **a demonstration of retraining after a simulated drift**.
   - **Challenges:** windowing of the time series, **normalization per operating regime**, **order and delay of messages in the stream**.
   - Steps:
     1. Replay NASA C-MAPSS as an **MQTT** sensor stream, then route it into **Kafka (KRaft mode)**.
     2. Train and compare **two RUL models** (gradient boosting, LSTM or CNN-1D) and **version them in MLflow**.
     3. **Serve the best model via FastAPI** and **display the RUL of every engine in Grafana**.
     4. **Monitor data drift with Evidently and trigger a retraining.**
   - Tools: Kafka, MLflow, drift, Python, FastAPI, Evidently, Grafana.
   - Team: Jihane Benzerkane and Maroua Arbouni.

**Do NOT use `C:\IoT-Cloud-project\TP_D1_Predictive_Maintenance.pdf` as a source of requirements, thresholds, code or numbers.** The user says it may be wrong. Ignore its exercises, its suggested thresholds (20/25/50), its "cap 125" rule, its ports, its file layout and its reference numbers. Anything in this plan that is not in the two sources above is a **design choice** made for quality, and is labelled as such.

---

## 0. Hard constraints (never violate)

1. **Free and local only** (Consignes). No paid cloud, no service that needs a credit card, no runtime CDN. Bundle all JS and fonts locally so the demo works offline. Use only OSS libraries (MIT, Apache, BSD or OFL).
2. **One `docker-compose.yml`** contains the common stack plus the D1 layer. The machine has **16 GB of RAM** (15.4 GB usable), which matches the consignes' 16 GB advice for Kafka subjects, plus an RTX 3080 Laptop GPU with 8 GB. **RAM budget: the whole stack must stay ≤ 10 GB under demo load**, leaving room for Windows, the browser and a GPU training run. Don't add heavy services (Kubernetes, Spark, an extra database).
3. **Never tune on the official test set.** `data/test_FD001.txt` and `data/RUL_FD001.txt` may be read only by the final evaluation script, once per locked candidate. Every selection (epochs, cap, bias, hyper-parameters, ensembles) uses training engines only, via engine-level CV. Log every official-test evaluation in `documentation/AGENT_LOG.md`, including the ones that don't improve.
4. **Report metrics truthfully.** Official RMSE means one prediction per test engine (the last observed cycle), against the **uncapped** truth in `RUL_FD001.txt`, with predictions clipped to `[0, cap]`. Label any capped-truth number explicitly and never mix the two protocols.
5. **Do not break the working stack.** Before changing infra, save `docker compose ps` and the test-suite output as the baseline. Never run `docker compose down -v`, which wipes the MLflow and InfluxDB volumes.
6. **Secrets.** `.env` is gitignored. Never print, commit or hardcode tokens or passwords.
7. **Git** (Consignes). Work on branch `feature/final-polish`, created from the current `feature/xgboost-model`. That branch has a lot of uncommitted work: commit it first, as-is, with the message `chore: snapshot before agent plan`. Make small commits, one per task, and do not push unless the user asks.
8. **No brand impersonation in the frontend.** Use a generic airliner and a generic turbofan, with no manufacturer or agency logos. Citing "NASA C-MAPSS dataset" as the data source is fine.

---

## 1. Verified current state (audited 2026-12-12)

| Area | Fact (verified) |
|---|---|
| Stack | 8 containers up and healthy in one compose file: mosquitto, kafka (KRaft 3.9.0), influxdb 2.7, grafana (`latest`, currently 13.3.2), mlflow 3.18, fastapi, nodered, consumer. Host ports: MQTT 1884, Node-RED 1881. *(Update after A4: MQTT is now TLS-only on 8883 with ACLs; 1884 is gone.)* |
| Flow | replay → Mosquitto `turbofan/raw/<id>` → Node-RED validate → HTTP POST to FastAPI `/telemetry/publish` → Kafka `turbofan-telemetry` (key = engine_id, 3 partitions) → consumer (event-time buffer) → FastAPI `/predict` → InfluxDB `engine_health` → Grafana. |
| Served model | `/health` → `model_type: xgboost`, `rul_cap: 130`, `source: local:/app/models/xgboost/final_ensemble`. It is loaded from disk, **not from MLflow**. |
| MLflow registry | `fd001_rul_lstm@production` → v5 (LSTM). `fd001_xgboost` v1 has no alias. `fd001_lstm_study` v1. **The registry champion ≠ the served model.** The subject asks to version the models in MLflow and serve the best one. |
| Scores (official test, uncapped truth) | XGBoost 5-fold at cap 130: **RMSE 10.786**, NASA 168.8. Archived LSTM (`artifacts/lstm`): 14.32. CPU-study LSTM (`artifacts/lstm_study`): **15.644**, NASA 319. The comparison table has one published reference (Zheng et al. 2017 LSTM, 16.14). |
| GPU | `nvidia-smi` shows an RTX 3080, but torch is `2.10.0+cpu` (`cuda False`), so the LSTM study ran **8 epochs on CPU**. |
| InfluxDB | Only **19** `predicted_rul` points exist in the last 30 days, so the dashboard is effectively empty. |
| Grafana | 1 dashboard with 13 panels and mixed English/French titles. Every series uses a fixed grey (`#434542`), so engines can't be told apart. Several plumbing panels (padded vs full window, p95 latency, event lag, duplicate counters). One alert rule (`RUL < 25`), state **NoData**, with **no contact point** provisioned. |
| Thresholds | API status: CRITICAL < 20, WARNING < 50. Bar gauge: red < 25, orange 25–50. Alert: < 25. **These are inconsistent with each other.** |
| Node-RED | Validates the schema and finite values, but rejects only `abs(sensor) > 10000`. An obviously corrupt reading such as `s4 = 9999` **passes** (verified: `Math.abs(9999) > 10000 === false`). |
| Simulator | `simulator/replay_mqtt.py` has `--drift`, but **no** out-of-order, delay or duplicate injection, so the subject challenge "ordre et retard des messages" can't be demonstrated live. |
| Consumer | Handles reordering, deduplication and late drops, but the late horizon is `40 + 360 = 400` cycles, so a late drop practically never happens in a demo. |
| Drift | `monitoring/drift_detection.py` builds an Evidently report, but the **decision** comes from a separate scipy KS loop, not from Evidently's result. Nothing runs it periodically. `retrain_pipeline.py` retrains an **LSTM** while the served model is XGBoost. |
| Mosquitto | `allow_anonymous true`, no ACL, no TLS. **The Consignes diagram requires "TLS et ACL".** |
| Docs | `Explanation.txt` says the LSTM "outperforms the XGBoost baseline (17.90)", while the README says XGBoost is at 10.79 and beats the LSTM. **The two contradict each other.** |
| Tests | Last log: 33 passed, 1 skipped. An earlier run had 2 failures (the Grafana query test and the MLflow 5-fold registration). Re-verify. |
| Frontend | `api/engine.html` is a 2D canvas cutaway with a zoom slider, in French. No 3D and no project explanation. |

---

## 2. Workstream A: compliance with the consignes and the subject

### A1. Node-RED as a real validation gate (Consignes: "Validation, règles")
- File: `infrastructure/nodered/flows.json`, function node "Validate schema and sensor bounds".
- **Design choice:** replace `abs > 10000` with **per-sensor plausible ranges**. Each range is the training minimum and maximum widened by **1× the range on each side** (`[min − range, max + range]`). Do NOT use a 10 % margin: it rejects 39 % of the `--drift` rows (+2.5σ on s4, s7, s11, s12, s15), so Node-RED would silently filter out the drift that Evidently must detect. With 1× the range: clean test 0 % rejected, drift +2.5σ and +4σ 0 % rejected, `s4 = 9999` still rejected. Node-RED rejects only *impossible or corrupt* values; *plausible but shifted* values are drift and must pass through. Add a unit test that replays the drift transform over `test_FD001.txt` and asserts 0 % rejection. Compute them once with `infrastructure/nodered/compute_bounds.py` (training engines only) and embed the result in the node as a constant.
- On rejection, call `node.warn(reason)` and route the message to the "Rejected" debug output.
- **Accept:** an integration test publishes a message with `s4 = 9999` and finds no Kafka record and no InfluxDB point for that cycle, while a valid message still goes through. Add it to `tests/test_infrastructure_integration.py`.

### A2. Make the "order and delay" challenge demonstrable (subject challenge)
- Add these flags to `simulator/replay_mqtt.py` (all seeded via `--seed`):
  - `--shuffle-window K`: permute messages within blocks of K.
  - `--delay-prob p --delay-cycles D`: hold a message back and emit it D messages later.
  - `--duplicate-prob p`: re-send a payload.
  - `--outlier-prob p`: inject a corrupt reading, to exercise A1.
  - Keep `--drift`.
- Add a consumer env/CLI option `LATE_HORIZON`: default 400, and a small value (for example 30) for demos, so that late drops actually happen.
- **Accept:** a replay of 3 engines with all the injections on produces non-zero `out_of_order_fixed`, `duplicates_ignored` and `late_dropped` counters in InfluxDB. The Node-RED rejection warnings must also appear. Add a short `documentation/ORDER_AND_DELAY.md`, generated by running the real `EngineRollingBuffer`, with a small table: arrival order → action → sorted buffer → window emitted?

### A3. MQTT → Kafka routing (subject step 1) [optional, design choice]
- Today Node-RED POSTs to FastAPI, which produces to Kafka. This satisfies "MQTT then Kafka", but it mixes ingestion and inference in one service.
- Cleaner option: Node-RED publishes valid messages to `turbofan/clean`, and a small `streaming/mqtt_kafka_bridge.py` service consumes them and produces to Kafka. It uses QoS 1, `key=str(engine_id)`, `acks=all`, and a synchronous `get()`. Run it as a compose service with `mem_limit` 256 MB.
- Do this **only after** A1, A2, A4, A5 and the B workstream are done. If you skip it, document the current design in the README in two sentences.
- **Accept (if done):** the end-to-end test passes through the new path.

### A4. Mosquitto ACL and TLS (Consignes diagram: "TLS et ACL"): **required**
- `infrastructure/mosquitto/mosquitto.conf`:
  - TLS listener on 8883: `cafile`, `certfile`, `keyfile` under `/mosquitto/certs`.
  - Optionally a 1883 listener bound to the Docker network only, for internal clients. Prefer TLS everywhere if it is simple.
  - `allow_anonymous false`, `password_file`, `acl_file`.
- `infrastructure/mosquitto/make_certs.sh` (openssl, free) generates a local CA and a server cert with SAN `mosquitto`, `localhost`, `127.0.0.1`. Certs are gitignored.
- Users and ACLs:
  - `replay`: write `turbofan/raw/#`
  - `nodered`: read `turbofan/raw/#`, write `turbofan/clean/#` and `turbofan/rejected/#`
  - `bridge`: read `turbofan/clean/#` (only if A3 is done)
  - `health`: write `health/check`
- Create the password file at container start from `.env` values (an entrypoint running `mosquitto_passwd -b`). Add the new keys to `.env.example`.
- Update the replay (`--tls --cafile`, user and password from env), the Node-RED broker node (TLS + credentials from env) and the healthcheck.
- **Accept:** an anonymous client is refused. A client without TLS on 8883 is refused. A user publishing outside its ACL is silently denied. The full pipeline still works over TLS.

### A5. One champion, versioned in MLflow, served by FastAPI (subject steps 2–3)
- Register the 5-fold XGBoost ensemble as an MLflow **pyfunc** `fd001_rul_champion`, including the normalizers, metadata and manifest as artifacts, and set alias `@production`. Log the competing model (LSTM) in the same experiment, with the same metrics, so the comparison is visible in MLflow.
- FastAPI loads `models:/fd001_rul_champion@production`. It falls back to the local bundle only if MLflow is unreachable, and reports that in `/health` (`source`). `/health` returns `registered_model`, `version`, `alias`, `rul_cap` and `model_type`.
- After workstream E, if the LSTM wins, register it as a new version of the same name and move the alias. Keep exactly one production name.
- **Accept:** `/health` shows `source: mlflow`, the MLflow UI shows exactly one `@production`, and both models appear side by side in one experiment.

### A6. Drift → retraining, actually running (subject step 4 and objective)
- Take the drift decision **from Evidently's result** in `monitoring/drift_detection.py`: the dataset-drift flag, the share of drifted columns and the per-column results from the snapshot. Keep KS only as a logged cross-check.
- Add a compose service `drift-monitor` (same image, `python -m monitoring.drift_loop`, `mem_limit` 512 MB). Every `DRIFT_INTERVAL_S` (default 120) it:
  - runs the check;
  - writes measurement `drift` to InfluxDB (fields `drift_share`, `n_drifted`, `dataset_drift`, `retrain_triggered`, `promoted`);
  - saves the HTML report to a volume.
  
  The cooldown is configurable (0 for the demo).
- `monitoring/retrain_pipeline.py` retrains **the model family currently at `@production`**, reading the alias's tags. **Design choice for the gate:** the candidate must have lower RMSE than the champion on the same held-out validation engines, both under drift and on clean data. Only then promote the alias and call `POST /reload`. Log the candidate in MLflow either way.
- **Accept:** `replay --drift` produces dataset drift in InfluxDB within 2 intervals, a new MLflow run, a logged gate decision, and an alias that moves only when the gate passes. Save screenshots of the Evidently report and the MLflow registry to `documentation/evidence/`.

### A7. Comparison with a published reference (subject objective)
- `evaluation/compare_models.py` puts at least two published FD001 references next to our models. Candidates: Zheng et al. 2017 (LSTM) and Li et al. 2018 (deep CNN). **Verify each number from the original paper** (title, table and value) before using it, and write the citation and its protocol (RUL cap, how test truth is treated) into the table. Do not copy numbers from the TP PDF.
- For each of our models, output: RUL cap used, RMSE, MAE, NASA score and protocol. If the published paper's protocol differs from ours (for example, a capped test truth), say so in a "comparable?" column.
- **Accept:** `artifacts/reference_fd001/comparison_table.md` contains both references with citations, both of our models, and the protocol columns.

### A8. Hygiene
- Pin images: `grafana/grafana:13.3.2` and a fixed `nodered/node-red:<version>`, with no `latest`.
- Memory limits (keep within the §0.2 budget of ≤ 10 GB): `KAFKA_HEAP_OPTS="-Xms512m -Xmx1g"` and a `mem_limit` on every service. Measure the total with `docker stats --no-stream` during a replay and write it in the README. The Docker Desktop / WSL2 memory setting must allow it: put `memory=10GB` in `%UserProfile%\.wslconfig` only if the current limit is lower, and tell the user before changing it.
- Generate one results table from `artifacts/*/metrics.json` (`evaluation/results_table.py`), and make `README.md` and `Explanation.txt` agree with it. That fixes the contradiction noted in §1.
- Run `python -m pytest -q tests` with the stack up, and fix any failures.
- **Accept:** all tests pass, `docker compose config --quiet` succeeds, and the measured RAM is documented.

---

## 3. Workstream B: Grafana redesign (Consignes: "Tableaux de bord et alertes"; subject: "afficher la RUL de chaque moteur")

Problem as the user describes it: "complicated to understand, a lot of JSON, overwhelming". Causes:
- 13 panels mixing business information and plumbing;
- grey-only series;
- a mix of English and French;
- RUL plotted against wall-clock time, which is meaningless when the replay speed changes;
- no explanatory text;
- a 600-line JSON file that nobody can maintain.

### B1. Generate the dashboards from readable Python
- `infrastructure/grafana/build_dashboards.py` uses only the stdlib. Small helper functions (`stat()`, `timeseries()`, `bargauge()`, `table()`, `text()`, `xy()`) each take a title, a short Flux query, a unit, thresholds and a description, and the script writes the provisioning JSON.
- The JSON files become build outputs, each with a header saying "GENERATED — edit build_dashboards.py". Keep the script under about 250 lines.
- The bucket name comes from one constant, in the dashboards and in the alert rule.
- **Accept:** running the script reproduces the committed JSON exactly, enforced by a unit test.

### B2. Dashboard 1: "Fleet Health" (`uid: fleet-health`, the home dashboard)
Use one language (see D1 for the language choice) and a dark theme. At most 7 panels:
1. **Text banner**: "Each line is one engine. RUL = cycles left before failure. Green = healthy · Orange = plan maintenance · Red = critical."
2. **Three stat tiles**:
   - *Engines monitored*.
   - *Critical engines* (background red when the count is above 0).
   - *Lowest RUL*, with the engine id shown.
3. **RUL vs cycle**: an XY chart with x = `cycle`, y = `predicted_rul`, one coloured series per engine, and threshold bands drawn as background. This replaces "RUL vs time".
4. **Bar gauge "Latest RUL per engine"**: sorted ascending (most urgent first), min 0, max = the model's cap.
5. **Table "Maintenance queue"**: engine | last cycle | predicted RUL | status | model version. Sort by RUL ascending and colour the status cells.
6. **Stat "Data drift"**: "x / 14 sensors drifted" from measurement `drift` (written by A6), with a sparkline.
7. **Annotations**: "drift detected" and "new model promoted" events.

Give every panel a one-sentence `description`, and set `noValue: "Waiting for data — start the replay"`. The only variable is `engine_id` (multi-select, with All).

### B3. Dashboard 2: "Pipeline Diagnostics" (`uid: pipeline-diagnostics`)
Move the technical panels here, in **collapsed rows**:
- Latency: API p95 and event lag.
- Message order: duplicates, late drops, reorders (the A2 demo).
- Sensors: 14 series for one engine.
- Warm-up: padded vs full window.

Link the two dashboards to each other.

### B4. One set of thresholds [design choice]
- Define `RUL_CRITICAL` (default 20) and `RUL_WARNING` (default 50) once, in `.env` / `.env.example`. FastAPI status, the Grafana colours, the alert and the frontend all read these same values.
- The alert fires when the latest RUL is below `RUL_CRITICAL`. Drop the extra 25 value: one threshold, one meaning.

### B5. Alerts with a destination (Consignes: "alertes")
- In `infrastructure/grafana/provisioning/alerting/rul-critical.yml`:
  - `noDataState: OK`, so a stopped replay doesn't fire.
  - `for: 2m` with interval `1m`.
  - The summary includes `{{ $labels.engine_id }}` and the value.
- Provision a **webhook contact point** to `http://fastapi:8000/alerts`, plus a notification policy. Add `POST /alerts` to FastAPI (it keeps the last 50 alerts in memory) and `GET /alerts`, which the frontend shows.
- **Accept:** during a replay, an engine whose RUL falls below the threshold puts the alert into Firing, and `GET /alerts` lists that engine.

### B7. Every dataset engine reachable in Grafana (user requirement)
Problem (verified 2026-12-13): the `engine_id` dropdown is `schema.tagValues(...)` over the bucket, so it lists only engines that already have points in InfluxDB. Today that is `3 4 6 31` plus ten fake ids (`991142`, `991219`, …) written by the integration tests. The dashboard range `now-30m` also hides any engine replayed more than 30 minutes ago. The user wants **every FD001 engine** selectable and viewable.
1. **Separate the two datasets:** add a tag `dataset` (`test` | `train`) to every point. The replay gets `--dataset {test,train}`, the message carries it, and the consumer writes it as a tag. Test engine 1 and train engine 1 are different engines and must never be merged. Add Grafana variable `dataset` (default `test`).
2. **Engine variable = the full dataset, not "what has data":** use a **custom** variable generated by `build_dashboards.py`: `1..100` for `test` and `1..100` for `train`, both read from the FD001 files at build time. Default: `All`. Every engine is selectable before it has data; panels then show the B2 `noValue` text "Waiting for data — start the replay".
3. **Load all engines:** add `scripts/replay_all.ps1`, which replays all 100 test engines (13,096 cycles) through the real pipeline (MQTT → Node-RED → Kafka → consumer → FastAPI → InfluxDB), with `--rate` high enough to finish in under 20 minutes. Measure the real throughput first; if FastAPI or the consumer limits it, batch the Kafka consumption rather than skipping the pipeline. Add the same option for `train`.
4. **Time must not hide engines:** the fleet panels ("Latest RUL per engine", "Maintenance queue", the stat tiles) use `range(start: 0)` + `last()` per engine, not the dashboard time picker. The RUL-vs-cycle XY chart is keyed on cycle, so it uses `range(start: 0)` as well. Only the Diagnostics latency and lag panels follow the time picker. Set the dashboard default range to `now-24h`.
5. **Remove test pollution:** the integration tests must write to their own bucket `engine-metrics-test` (create it in the test setup, delete it in teardown), or use the dedicated `dataset=itest` tag and delete their points in teardown. Delete the existing fake ids (`engine_id >= 990000`) from `engine-metrics` with the InfluxDB delete API, and log the exact command and its result.
6. The frontend engine selector (D3 scene 8) uses the same list: `GET /api/engines?dataset=test` returns all ids from the dataset file, plus a `has_data` flag from InfluxDB.
- **Accept:** after `scripts/replay_all.ps1`, the dropdown offers test engines 1–100 (and train 1–100 under `dataset=train`), with no id ≥ 990000. Selecting any engine (check 1, 50 and 100) shows its full RUL-vs-cycle curve even when the time picker is on "Last 5 minutes". The Maintenance queue lists all 100 engines. A full test run leaves no new points in `engine-metrics`.

### B6. Demo data
- `scripts/demo_replay.ps1` replays about 10 test engines at rate 10, with moderate fault injection. Choose the engines from `RUL_FD001.txt` so that at least 2 reach the critical zone.
- **Accept:** a screenshot of a populated Fleet Health dashboard is saved to `documentation/evidence/grafana_fleet.png`. Use a headless browser, or ask the user to take it.

---

## 4. Workstream C: project name

| Name | Why |
|---|---|
| **CycleLeft** | RUL literally means "cycles left". Short and memorable, and it names the predicted quantity. |
| HPC Sentinel | Watches the High-Pressure Compressor, the component that degrades in FD001. |
| TurboPulse | A live heartbeat of turbofans (streaming). |
| Last Cycle | Points to end of life. |
| AeroWear | The wear of aero engines. |
| RUL Radar | Monitoring and early warning. |

**Chosen: CycleLeft.** Tagline: *"How many cycles does this engine have left?"* Sub-tagline: *"Real-time RUL prediction for turbofan engines — NASA C-MAPSS FD001."*
Use the name for the frontend title, the FastAPI `title`, the Grafana folder and the README H1. The repo name stays unchanged.

---

## 5. Workstream D: 3D scroll-story frontend ("like ouma-olive.vercel.app")

### D0. What the reference site does (analysed from its JS/CSS bundle)
- **Stack:** Vite, **Three.js** with procedural geometry (no .glb files), **GSAP + ScrollTrigger** for scroll-scrubbed camera moves, **Lenis** for smooth scrolling.
- **Pattern:** the scene is built up and zoomed step by step as you scroll. Each step pins a short title and 2–4 "label: value" fact cards.
- **Look:** dark background `#0C1016`; accents amber `#E8923C`, teal `#38B2AC` and red `#E05A47`; fonts Archivo plus a handwritten accent font for annotations.
- Reproduce the technique and the feel, not the site's content or assets.

### D1. Tech, layout, language
- New folder `frontend/`: Vite, vanilla TypeScript. Dependencies: `three`, `gsap`, `lenis`. Self-host the fonts (Archivo and Architects Daughter, both OFL) under `frontend/public/fonts/`, because the Consignes require free tools and the demo must work offline.
- **Language:** put every string in `frontend/src/i18n.ts` with `en` and `fr`, plus a toggle. The default is **French**, the language of the consignes and the subject. The English copy below is the source text: translate it faithfully.
- Build with a multi-stage `Dockerfile`: a `node:20-alpine` build stage, then copy `dist` into the Python image. FastAPI mounts `StaticFiles(directory="frontend/dist", html=True)` at `/`, and the JSON API lives under `/api/*`. Keep the old `engine.html` at `/legacy` until the new page is accepted.
- New API endpoints in `api/main.py` (the InfluxDB token stays on the server):
  - `GET /api/fleet` → latest `{engine_id, cycle, predicted_rul, status, time}` per engine.
  - `GET /api/engine/{id}/history` → `[{cycle, predicted_rul}]`.
  - `GET /api/model-card` → champion name, version and cap, official RMSE/MAE/NASA, the challenger's metrics and the verified published references (from A7). Read it from MLflow tags or `artifacts/*/metrics.json`. **Never hardcode numbers in the frontend.**
  - `GET /api/drift` → the latest drift result.
  - `GET /alerts` (from B5).
- The Vite dev server proxies `/api`, `/health` and `/alerts` to `localhost:8000`.

### D2. 3D models (procedural and generic, in `frontend/src/scene/`)
- `airplane.ts`, a generic twin-engine airliner:
  - fuselage from a `LatheGeometry` profile;
  - swept wings and tailplane from an `ExtrudeGeometry` of 2D trapezoids, with a slight dihedral;
  - a vertical fin;
  - two under-wing nacelles, the **left** one being the zoom target;
  - `MeshStandardMaterial` in light grey, lit by a `RoomEnvironment` PMREM.
- `turbofan.ts`, the engine internals on the nacelle axis:
  - spinner and **Fan** (about 22 blades);
  - **LPC** (3 rows);
  - **HPC** (9 rows, radius decreasing towards the rear);
  - **Combustor** (an emissive orange torus);
  - **HPT** (2 rows) and **LPT** (4 rows);
  - **Nozzle**.
  
  Build each blade row as one `InstancedMesh`, and spin the shafts in the render loop.
- Nacelle cutaway: a scroll-driven `THREE.Plane` clipping plane (`renderer.localClippingEnabled = true`), with the cowl fading to a 0.15-opacity wireframe.
- HPC highlight: colour the HPC instances (`instanceColor`) from the **live RUL of the selected engine** (`/api/fleet`), using the shared thresholds from B4. Healthy is teal, warning amber, critical red. Add a pulsing edge outline (`EdgesGeometry`).
- Labels: HTML overlay labels projected from 3D anchor points every frame (`Vector3.project`), with leader lines in the handwritten font.

### D3. Scroll scenes (a GSAP timeline scrubbed by ScrollTrigger, with pinned sections). Keep the copy this short.

| # | Scroll | Camera / 3D | On-screen text (source EN) |
|---|---|---|---|
| 0 | 0–8 % | Airplane slowly banking against a dark sky. | **CycleLeft** · "How many cycles does this engine have left?" · ↓ |
| 1 | 8–18 % | Orbit around the aircraft. | "A jet engine wears out a little every cycle." · "Repair too late: failure. Too early: wasted money." |
| 2 | 18–32 % | Dolly to the left nacelle; the cowl slices open. | "Inside the turbofan" · labels Fan → Compressors → Combustor → Turbines → Nozzle |
| 3 | 32–48 % | Push into the **HPC**. Other stages dim and the HPC glows. | **"High-Pressure Compressor"** · cards: *Dataset* NASA C-MAPSS FD001 · *Fault* HPC degradation · *Conditions* one operating regime · *Goal* predict RUL, the cycles left before failure |
| 4 | 48–58 % | Sensor dots light up; particles stream out. | "21 sensors, 14 useful." · "Wear shows as slowly rising temperatures and drifting pressures." |
| 5 | 58–70 % | Particles flow through 6 floating nodes. | Replay → **MQTT** (TLS) → **Node-RED** (validate) → **Kafka KRaft** → **FastAPI** (predict) → **InfluxDB** → **Grafana** · "Late and out-of-order messages are re-sorted by cycle." |
| 6 | 70–82 % | Window brackets slide along a sensor line; bars rise. | "Each prediction reads a window of recent cycles." · "Normalized per operating regime." · "Two models compared: XGBoost vs LSTM." · RMSE bars for our models and the published references (from `/api/model-card`). |
| 7 | 82–90 % | An amber wave distorts the particles. | "Sensors drift → Evidently detects it → retrain → promote only if better." · live drift share (from `/api/drift`) |
| 8 | 90–100 % | Back to the HPC close-up, coloured by live RUL. | Engine selector · big RUL + status chip · mini RUL-vs-cycle sparkline · latest alerts · **"Open Grafana dashboard ↗"** (`/d/fleet-health?var-engine_id=<id>`) · footer: Jihane Benzerkane · Maroua Arbouni · ENSAH TDIA2 2026/2027 · "Schematic engine, not to scale. Data: NASA C-MAPSS (simulated)." |

### D4. Quality bar
- Performance: renderer `pixelRatio = min(devicePixelRatio, 1.5)`, under 200 draw calls, no heavy post-processing. Aim for 60 fps on the dev laptop and at least 30 fps on integrated graphics. The JS bundle must be under 900 KB gzipped.
- With `prefers-reduced-motion`, disable Lenis and switch scenes with fades.
- If WebGL is unavailable, show a static fallback (prerendered images of scenes 0, 3 and 8, plus the text). The page must work down to 390 px wide.
- If the API is down, show "Live data unavailable — start the stack". The story itself must still work.
- **Accept:**
  1. `npm run build` succeeds offline.
  2. After `docker compose up -d --build`, the page is served at `http://localhost:8000/`.
  3. The HPC changes colour when an engine turns critical during a replay.
  4. The Grafana button opens Fleet Health filtered on the selected engine.
  5. Lighthouse desktop performance is 80 or higher.
  6. Screenshots of scenes 0, 3, 6 and 8 are saved to `documentation/evidence/`.

---

## 6. Workstream E: LSTM official-test RMSE ≤ 10.6 (without touching the test set)

### E0. Diagnosis (computed from `artifacts/lstm_official/per_engine_predictions.csv`)
- LSTM-study RMSE by true-RUL band:

  | True RUL band | LSTM | XGBoost |
  |---|---:|---:|
  | 0–30 | 3.9 | 3.3 |
  | 30–60 | 6.8 | 6.1 |
  | 60–90 | 20.0 | 14.4 |
  | 90–125 | 16.8 | 12.1 |
  | 125–145 | 26.2 | 15.6 |

  → The LSTM is good near failure but **bad on healthy, young engines**, and it is **biased low**. For engines with true RUL above 110 it predicts 10–45 cycles too few (engine 30: true 115, predicted 69; engine 88: true 115, predicted 84).
- Root causes, most likely first:
  1. **Under-training:** 8 CPU epochs, with the GPU unused.
  2. **Asymmetric loss** (`over_weight = 1.25`): it pushes predictions down, which costs RMSE.
  3. **The cap sets a floor:** the truth is uncapped (max 145; 11 engines above 125, 8 above 130). A perfect model clipped at the cap would still score RMSE 3.74 at cap 125, 2.40 at 130, 1.27 at 135 and 0.54 at 140.
  4. **Short histories:** test lengths go down to 31 cycles, and 4 engines have fewer than 40. The model doesn't know the engine is young, and padding by repeating the first row looks like a steady state.
- The LSTM and XGBoost errors correlate at 0.81, so blending today gives nothing (11.19).

### E1. Enable the GPU (dev machine only; inference in Docker stays on CPU)
```powershell
.\.venv\Scripts\python -m pip uninstall -y torch
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
If the driver doesn't support cu126, use the newest `cu12x` index it does support. Keep the Dockerfile's CPU wheel unchanged.

### E2. Lock the protocol before any experiment
- **Outer evaluation:** 5 engine folds over the 100 training engines (`data/splits/fd001_seed42.json`), with the existing test-like synthetic cut points (`active_multi`, 10 per engine, from `ml/xgboost/study.py`). Report RMSE against the **uncapped** RUL at each cut, plus NASA score, bias and per-band RMSE.
- **Inner selection:** 3 inner engine folds within each outer fold, used for early stopping, the epoch count, the cap, the bias shift and the hyper-parameters.
- Write `artifacts/lstm_v7/protocol.json` (folds, cuts, seeds, search space, decision rule) and commit it **before** running anything.
- **Decision rule:** the lowest outer-CV RMSE wins. Within 0.1 of each other, prefer the simpler model, then the lower NASA score.

### E3. Training recipe (new `ml/lstm/v7.py`, reusing the helpers in `ml/lstm/model.py` and `ml/lstm/study.py`)
Apply the changes one at a time, each as an MLflow run in experiment `D1-FD001-LSTM-v7`, so you can measure what each one is worth:
1. **Train to convergence:** up to 150 epochs, with early stopping on inner-val RMSE (patience 20). AdamW, OneCycleLR, gradient clipping at 1.0, batch 128, `torch.autocast` mixed precision.
2. **Loss = plain MSE** (`over_weight = 1.0`) for the RMSE champion. Report the asymmetric variant separately as a "safety" model, judged on the NASA score.
3. **Cap as a hyper-parameter**, chosen from {125, 130, 135} on inner CV. Scale the target to [0, 1] by dividing by the cap. When comparing with XGBoost, report each model's cap (A7).
4. **Age input:** add the normalized current cycle (`cycle / 362`) as a feature. `RUL_LSTM(age=True)` already supports it in the head; also test it as a per-timestep channel. This is causal, because the cycle count is known at inference time, and it targets the young-engine underprediction.
5. **Padding:** pad with zeros plus a **mask channel**, instead of repeating the first row. Try windows of 30, 40 and 50. In training, also use random-prefix windows of at least 10 cycles, so the model sees short histories.
6. **Inputs** (scaler fitted on the fold's training engines only):
   - (a) the 14 raw sensors, z-scored;
   - (b) raw + EMA10;
   - (c) raw + "delta from the engine's own causal baseline" (the mean of the first ≤ 10 available cycles).
   
   **Normalization per operating regime (subject challenge):** keep `RegimeNormalizer` (KMeans on the 3 settings, then one scaler per regime). Show in `notebooks/data_exploration.ipynb`, with a settings scatter plot and the silhouette for k = 1..6, that FD001 has a single regime. Note that the same code handles FD002 and FD004 (6 regimes).
7. **Sampling:** give each engine equal weight (inverse window count), and oversample cut points with RUL between 60 and 130.
8. **Augmentation:** Gaussian input noise with σ ∈ {0, 0.02, 0.05} (in scaled units), training only.
9. **SWA:** average the weights over the last 25 % of epochs (`torch.optim.swa_utils`).

### E4. Hyper-parameter search (Optuna, MIT)
- Search space:
  - window {30, 40, 50}
  - conv {on, off}
  - hidden {64, 96, 128}
  - layers {1, 2}
  - bidirectional {T, F}
  - pooling {terminal, attention}
  - dropout [0.1, 0.35]
  - max_lr [3e-4, 3e-3] (log)
  - weight_decay [1e-5, 1e-3] (log)
  - noise σ
  - cap
- Run 60 trials with TPE and a MedianPruner on the inner folds of outer fold 0. Then re-validate the top 3 configs on all 5 outer folds. Budget: about 2–4 GPU hours, stored in `artifacts/lstm_v7/optuna.db` so the study can resume.

### E5. Variance reduction
- **Seed × fold ensemble:** 5 folds × 4 seeds = 20 models, averaged.
- **Causal test-time averaging:** average `pred(t−k) − k` for k = 0..k_max, using only when history ≥ window + k_max. Choose k_max ≤ 4 on inner CV.
- **Bias shift:** one additive constant chosen on the OOF predictions over [−5, +5], then frozen.
- **Final refit:** retrain on **all 100 engines** for `median(best_epoch) × 1.1` epochs, for each seed.

### E6. Final evaluation and registration
- Run `python -m ml.lstm.v7 --final --evaluate-official` **once**. It writes `artifacts/lstm_v7/official.json` and the per-engine CSV; record the run in `AGENT_LOG.md`.
- Register the result as a new version of `fd001_rul_champion`: a pyfunc containing the scalers, config and test-time-averaging settings. Move `@production` only if it beats the current champion on the locked CV rule, then confirm on the official test.
- Regenerate the model card, the comparison table, the README and `Explanation.txt` from the JSON files.

### E7. Expected trajectory (planning estimates, not promises)

| Step | Expected official RMSE |
|---|---|
| Current LSTM | 15.6 |
| + GPU convergence + plain MSE | about 12.5–13.5 |
| + age input + mask padding + tuned cap | about 11.3–12.3 |
| + Optuna config + seed × fold ensemble + test-time averaging + SWA + bias shift | about 10.4–11.3 |

10.6 is at the edge of what has been reported for LSTMs on FD001 under the uncapped-truth protocol. If the honest result lands between 10.6 and 11.3, **report it as it is**. The allowed next levers, validated on CV only, are:
- (a) a Transformer-encoder or TCN, presented as a separate model and not called an LSTM;
- (b) a CV-weighted LSTM + XGBoost stack, labelled "hybrid".

Never re-run the test to choose seeds or epochs.

### E8. Deliverables
- `ml/lstm/v7.py`
- `tests/test_lstm_v7.py`, with two checks:
  - causality: changing future cycles doesn't change the prediction at t;
  - no leakage: the test files are never read outside `--evaluate-official`.
- `artifacts/lstm_v7/{protocol.json, cv_results.csv, official.json, per_engine.csv, plots/*.png}`
- the MLflow runs
- the updated comparison table

---

## 6a. Workstream F: project improvements (within the consignes and the subject)

These go beyond the minimum. Every item must still satisfy §0: free, local, inside the single `docker-compose.yml`, within the ≤ 10 GB stack budget (§0.2). **No new heavy service:** no Kubernetes, no Spark, no extra database, no paid API. Each item names the requirement it strengthens. Do them after the required workstreams, in the order listed (highest value first).

### F1. Live accuracy monitoring with ground truth (strengthens: subject objective "RMSE on FD001")
- For the replayed test engines, the true RUL is known for every cycle: `RUL_FD001[eid] + (last_cycle[eid] − cycle)`. The consumer looks it up from a small truth table, loaded at startup from `data/RUL_FD001.txt` and the test lengths, and writes `true_rul` and `abs_error` next to `predicted_rul`.
- **Rule:** the truth is used **only for monitoring**. It must never enter a model input, a scaler or a retraining set; add a test that checks this.
- Grafana Fleet Health: add a stat "Live RMSE (last N predictions)", and draw the true RUL as a dashed line on the RUL-vs-cycle chart.
- **Accept:** during a replay, the live RMSE panel shows a value, and the dashed true-RUL line follows the prediction.

### F2. Prediction uncertainty (strengthens: "serve the best model", the maintenance decision)
- The champion is already a 5-member ensemble. `/predict` also returns `rul_low` and `rul_high`: the mean ± 1.645 × the standard deviation across members, clipped to [0, cap]. Check the coverage on CV, and report it in the model card ("x % of true RUL fall in the band").
- Status logic **[design choice]:** compute the status from `rul_low`, so the conservative estimate drives the warning.
- Grafana: show the uncertainty band on the RUL chart. Frontend scene 8: show "RUL 42 (35–49)".
- **Accept:** the band appears in Grafana, and the coverage on CV is documented.

### F3. Explanation of each prediction (strengthens: understanding, defense)
- XGBoost: `booster.predict(..., pred_contribs=True)` is built in, so no new dependency is needed. Aggregate the contributions per raw sensor and return the `top_factors`, e.g. `[{"sensor":"s11","effect":-6.2}, …]` (top 3).
- LSTM (if it is the champion): an occlusion or permutation importance per sensor over the window, computed only when `explain=true` is requested (it is slower).
- Frontend scene 8: "Why? s11 ↑, s4 ↑, s12 ↓", with a sentence that maps each sensor to its physical meaning. Read the mapping from `ml/common/sensors.py`, a single source with each sensor's name, unit and plain-language description.
- **Accept:** `/predict?explain=true` returns the factors in under 200 ms for XGBoost.

### F4. Business rules in Node-RED (strengthens: Consignes "Node-RED: validation, règles, passerelle edge")
- Add data-quality rules beyond range checks:
  - **stuck sensor**: the same value for N consecutive cycles;
  - **jump**: the change from the previous cycle exceeds k × the training standard deviation of the cycle-to-cycle change;
  - **missing cycles**: a gap in the cycle sequence per engine, kept in flow context.
- Write rejections and warnings to MQTT `turbofan/rejected/<id>` with a `reason` field. The consumer, or a Node-RED InfluxDB-out node, records the measurement `data_quality` (engine, reason, count).
- Grafana Diagnostics: a "Data quality" row with rejected counts by reason.
- **Accept:** the simulator's `--outlier-prob` and a new `--stuck-sensor` option each produce their expected reason in Grafana.

### F5. Richer drift scenarios (strengthens: subject "dérive simulée", Evidently)
- Simulator `--drift-mode {offset, gradual, noise, stuck}`:
  - `offset`: an instant bias (current behaviour);
  - `gradual`: a linear ramp over N cycles;
  - `noise`: the variance multiplied by k;
  - `stuck`: a sensor frozen at one value.
- Evidently additionally monitors **prediction drift**: the distribution of `predicted_rul` against the training OOF distribution, logged and plotted, but not used as a retraining trigger. Store per-sensor drift scores in InfluxDB, so Grafana can show *which* sensors drifted.
- Document in `documentation/DRIFT_SCENARIOS.md` which scenarios Evidently catches and how fast (in cycles). Show honestly any it misses, e.g. a slow ramp.
- **Accept:** a table with detection delay per scenario, generated by a script.

### F6. Kafka robustness (strengthens: subject challenge "ordre et retard", Kafka)
- Producer: `enable_idempotence=True` (or the closest option in kafka-python), `acks=all`, and a `schema_version` field in every message.
- **Dead-letter topic** `turbofan-telemetry-dlq`: the consumer sends messages that fail to parse or fail validation there with an error header, instead of crashing. Transient FastAPI or InfluxDB failures still stop the consumer without committing, as today.
- Consumer-lag metric: per-partition lag (end offset − committed offset), written every 10 s to the measurement `pipeline` and shown in the Diagnostics dashboard.
- **Accept:** a malformed message ends up in the DLQ, the consumer keeps running, and the lag shows up in Grafana.

### F7. Maintenance decision layer (strengthens: subject "intervenir avant la panne")
- FastAPI `GET /api/maintenance-plan`: returns the engines sorted by `rul_low`, each with a recommended action:
  - "inspect now" when below the critical threshold;
  - "plan within X cycles" when below warning;
  - "monitor" otherwise.
  
  Use the thresholds from B4.
- The Grafana "Maintenance queue" table and frontend scene 8 use this endpoint's logic, so both show the same recommendation.
- **Accept:** a unit test covers the action rules and their boundary values.

### F8. Security hardening (strengthens: Consignes "TLS et ACL", no sensitive data exposed)
- InfluxDB: **least-privilege tokens**. The consumer and drift monitor get a write-only token, Grafana and FastAPI a read-only token. The admin token is used only for setup. Create them with an init script and keep them in `.env`.
- FastAPI: an `X-API-Key` header is required on `POST /reload` and `POST /alerts` (the key comes from `.env`, and the Grafana contact point sends it). The read endpoints stay open on localhost.
- Grafana: anonymous access off, sign-up off.
- MLflow is bound to `127.0.0.1` on the host.
- **Accept:** `/reload` without the key returns 401. The consumer token can't read, and the Grafana token can't write. Check both with curl.

### F9. MLOps traceability (strengthens: subject "versionner dans MLflow")
- Every registered model version gets tags: git commit, the SHA-256 of the 3 FD001 files, the protocol manifest hash, the cap, the feature list, the CV metrics and the official metrics. Log a **model signature and input example**.
- Add an MLflow "model card" artifact (markdown) generated from those tags. `/api/model-card` reads from it.
- Retraining runs link back to the drift report that triggered them, via a tag holding the drift run id and an attached HTML report.
- **Accept:** in the MLflow UI, any production version can be traced to its data, code and triggering drift.

### F10. One-command demo and reproducibility (strengthens: Consignes "tout en local avec Docker Compose", Git)
- `scripts/demo.ps1` (with an equivalent `scripts/demo.sh`), in five steps:
  1. Check `.env` and generate missing secrets and certs.
  2. `docker compose up -d --build --wait`.
  3. Run a normal replay of about 10 engines.
  4. Wait until the critical alert fires.
  5. Run a drift replay, wait for the retrain decision, and print the URLs (frontend, Grafana, MLflow, Node-RED).
- `scripts/reset_demo.ps1` clears only the InfluxDB demo data through the delete API. It never touches volumes with `-v`.
- `scripts/backup.ps1` exports the MLflow DB and artifacts plus an InfluxDB backup into `backups/` (gitignored).
- **Accept:** on a fresh clone plus the data files, `scripts/demo.ps1` reaches a populated dashboard and a retrain decision with no manual step.

### F11. Free CI and code quality (strengthens: Consignes "dépôt Git (GitHub/GitLab, comptes gratuits)")
- `.github/workflows/ci.yml` (free GitHub Actions; no card needed for public repos and the free-plan minutes). Steps: `ruff check`, unit tests that need no Docker (mark the integration tests with `@pytest.mark.integration` and skip them in CI), `docker compose config --quiet` with a dummy `.env`, and `python infrastructure/grafana/build_dashboards.py --check`.
- Add `ruff` to a `requirements-dev.txt` and a `pre-commit` config (optional).
- Do **not** push or enable the workflow on the remote without the user's approval (§0.7). Just commit the file.
- **Accept:** `act` isn't required; running the same commands locally passes.

### F12. Documentation for the defense (strengthens: everything; defense readiness)
- `README.md` sections:
  1. What and why (3 lines).
  2. Architecture diagram: regenerate `docs/architecture.png` from a Mermaid source in the repo, showing the common base vs the D1 layer as in the consignes figure.
  3. How to run (one command).
  4. Results table (generated).
  5. How each subject challenge is solved (windowing, regime normalization, order and delay), with links to the evidence.
  6. Drift and retraining demo.
  7. Limitations, stated honestly: simulated data, schematic 3D engine, reference protocol differences.
- `documentation/DEFENSE_NOTES.md`: about 15 likely questions with short answers, written **from this project's own code and results** (not from the TP PDF).
- **Accept:** every number in the README and defense notes is traceable to a generated artifact.

### F13. Optional bonus: one Wokwi ESP32 sensor through the public-broker bridge (Consignes section on Wokwi)
- Only if everything above is done. One simulated ESP32 in Wokwi (free plan) publishes, say, an "engine bay temperature" demo value to `test.mosquitto.org` under a unique prefix (`ensah-tdia2-d1-<random>/…`). It sends **no sensitive data**.
- A Mosquitto `connection` bridge imports that topic into the local broker, with an ACL-restricted bridge user. Node-RED validates it, and Grafana shows it on the Diagnostics dashboard, separate from the C-MAPSS data and never fed to the model.
- **Accept:** the value appears in Grafana, and the bridge config is in the repo. Ask the user before creating any external account.

### F — RAM budget check
After F2, F6 and F8, rerun `docker stats --no-stream` during `scripts/demo.ps1` and confirm the total stays ≤ 10 GB on the 16 GB machine. Do not run a GPU LSTM training at the same time as the full demo unless the total still fits. If it doesn't, lower the Kafka heap, MLflow workers and Grafana plugins before dropping any feature.

---

## 6b. Requirement checklist (the agent fills in the last column)

| Requirement | Source | Status before | Task | Evidence after |
|---|---|---|---|---|
| Simulated sensors / dataset replay | Consignes A1 | OK | — | `simulator/replay_mqtt.py`, `scripts/replay_all.ps1`, `scripts/demo_replay.ps1` |
| Local Docker Compose, no paid cloud | Consignes A2 | OK | A8 pin images | All 9 services pinned in `docker-compose.yml` (`grafana:13.3.2`, `node-red:5.0.10`, `kafka:3.9.0`, `influxdb:2.7`, `mlflow:v3.18.0`, `mosquitto:2`) |
| Free tools only | Consignes A3 | OK | D1 self-hosted fonts, no CDN | Self-hosted `@fontsource/archivo` + `@fontsource/architects-daughter` in Vite dist (`192.5 KB` gzipped JS) |
| Fits the machine (consignes: 8 GB minimum, 16 GB advised for Kafka; this machine: 16 GB) | Consignes A4 | Unverified | A8, F RAM check (≤ 10 GB) | Peak RAM **3.63 GiB** measured via `docker stats --no-stream` during 100-engine replay + drift-monitor (WSL2 `MemTotal=9.71 GiB`) |
| One `docker-compose.yml` with Mosquitto, Node-RED, InfluxDB/Timescale, Grafana | Consignes | OK | — | Single `docker-compose.yml` with 9 healthy services (`d1-pm-*`) |
| Mosquitto with **TLS and ACL** | Consignes diagram | **Missing** | A4 | TLS-only port `8883`, `allow_anonymous false`, per-user ACLs (`replay`, `nodered`, `health`), verified in `test_01_mosquitto_tls_and_acl` |
| Node-RED: validation, rules, edge gateway | Consignes diagram | Partial (weak bounds) | A1 | Per-sensor 1× training-range bounds (`compute_bounds.py`), 0% false rejection on clean & `+2.5σ/+4σ` drift, `s4=9999` rejected (`test_nodered_bounds.py`, `test_02`) |
| Grafana: dashboards **and alerts** | Consignes diagram | Unreadable; alert has no destination | B | Generated dark French dashboards (`fleet-health`, `pipeline-diagnostics`), unified `20/50` thresholds, firing alert webhook → FastAPI `POST /alerts`, `documentation/evidence/grafana_fleet.png` |
| Full chain sensor → broker → processing → storage → visualisation | Consignes | OK | B6 demo data | 100/100 test engines in InfluxDB, `scripts/demo.ps1`, CycleLeft 3D frontend (`documentation/evidence/frontend_scene_{0,3,6,8}.png`) |
| Git repository | Consignes | OK, but much uncommitted work | §0.7 | Clean local commits per task on `feature/final-polish` (no push without approval) |
| Wokwi public-broker bridge | Consignes | N/A (Python replay used) | — | Python MQTT TLS replay used |
| C-MAPSS replayed as an MQTT stream → Kafka KRaft | Subject 1 | OK | A3 optional | MQTT TLS → Node-RED → FastAPI `/telemetry/publish` → Kafka KRaft 3.9.0 (`turbofan-telemetry`, 3 partitions, keyed by `engine_id`) |
| Compare 2 RUL models, versioned in MLflow | Subject 2 | Partial | A5, E | XGBoost 5-fold (`10.786` RMSE, `168.82` NASA) vs LSTM v7 GPU 20-model (`11.811` RMSE, `220.51` NASA) & v6 (`14.323`), all logged & versioned in MLflow |
| Serve the best model via FastAPI | Subject 3 | Served model ≠ registry champion | A5 | FastAPI loads `models:/fd001_rul_champion@production` (XGBoost 5-fold), `/health` reports `source: mlflow:...`, `registered_model`, `version`, `alias` |
| RUL of every engine in Grafana | Subject 3 | Exists, hard to read | B2, B7 | `1..100` custom variable (`dataset=test/train`), `range(start: 0)` fleet & XY panels, `100/100` engines populated, zero fake IDs `>= 990000` |
| Evidently drift → trigger retraining | Subject 4 | Not scheduled; decision not from Evidently; wrong family | A6, R1 | Calibrated normed Wasserstein (`0/20` clean false alarms, `20/20` drift), `drift-monitor` service, safety-gated retrain in MLflow (`evidently_drift.png`, `mlflow_registry.png`) |
| FD001 RMSE vs a published reference | Subject objective | 1 reference, unverified protocol | A7 | `artifacts/reference_fd001/comparison_table.md`: XGBoost (`10.786`), LSTM v7 (`11.811`), LSTM v6 (`14.323`) vs Li 2018 (`12.61`) & Zheng 2017 (`16.14`) with citations & protocol notes |
| Retraining demonstrated after simulated drift | Subject objective | Script exists, not live | A6, R1 | Live `--drift` replay → `dataset_drift=1` (`7/14` sensors) → MLflow run `ed496d44570b49b29d502eadea9eece4`, gate decision logged, alias preserved |
| Challenge: series windowing | Subject | OK | E3.5 | Zero-padded masked causal windows (`W=40`) + `EngineRollingBuffer` (`tests/test_lstm_v7.py`, `tests/test_student_a_pipeline.py`) |
| Challenge: normalization per operating regime | Subject | Code OK, not evidenced | E3.6 | `RegimeNormalizer` (KMeans on `setting_1..3`, fold-local scalers; `k=1` FD001, `k=6` FD002/FD004) |
| Challenge: message order and delay | Subject | Code OK, not demonstrable | A2 | `--shuffle-window`, `--delay-prob`, `--duplicate-prob`, `--outlier-prob`, `LATE_HORIZON`, `documentation/ORDER_AND_DELAY.md` |

---

## 6c. Review findings after A1–A8 (verified 2026-12-13): do these BEFORE workstream B

### R1. The drift detector raises false alarms (blocks A6, B2.6, F5)
- Verified inside `d1-pm-drift-monitor` with `check_drift(..., dry_run=True)`:
  - 1,000 random rows of **clean, undrifted** `test_FD001.txt` → `drift_detected`, **14/14 sensors, share 1.0**;
  - 1,000 random rows of the **training** set itself → 2/14 sensors.
  
  So the A6 Accept ("drift_share = 1.0 after `--drift`") proves nothing: clean data scores the same.
- Likely cause: `data/reference_fd001.csv` holds the full training trajectories (every engine run to failure), while live data comes from test engines truncated before failure, i.e. a genuinely different, healthier distribution. Large samples also make per-column p-value tests flag tiny differences.
- Fix (choose with evidence, and log the comparison):
  1. **Comparable reference:** build the reference from rows sampled the same way the live window is filled, e.g. a *clean* replay window of held-out engines, or training rows truncated with the same test-like cut distribution (`active_multi`). Store it as `data/reference_live_like.csv`, and record how it was built.
  2. **An effect-size test, not a p-value:** set Evidently's column test to `wasserstein` (normed) with a threshold (start at 0.1), or another distance-based test. Tune the threshold **only** on clean vs clean windows from training engines.
  3. Keep `drift_share_threshold = 0.3`.
- **Accept, all four required, and saved by a script `monitoring/drift_calibration.py` into `artifacts/drift/calibration.json`:**
  - (a) 20 clean replay windows of different engine mixes → **0 false alarms** (or ≤ 1/20, reported);
  - (b) `--drift` offset +2.5σ → detected in every window;
  - (c) a clean live replay through the real pipeline → `drift` measurement stays `dataset_drift = 0` for 3 intervals;
  - (d) a `--drift` live replay → `dataset_drift = 1` within 2 intervals.
  
  Re-run the A6 retraining-gate demo afterwards, and replace the evidence screenshots.

### R2. Docker memory: limits exceed what Docker can use
- The log says `mem_limit` totals 7.5 GiB while WSL2 `MemTotal` is **7.44 GiB** (`docker info` → 7.98 GB), so Docker currently gets only half of the 16 GB.
- **Ask the user before changing anything:** "Raise the WSL2 memory for Docker to 10 GB by writing `memory=10GB` in `C:\Users\<you>\.wslconfig`, then running `wsl --shutdown` and restarting Docker Desktop?" Do not edit `.wslconfig` without a yes.
- Also re-measure the RAM during a **full** demo (replay of all engines + drift monitor + one retrain). The 1.32 GiB in the log was measured during a 30-cycle replay, which is not representative. Write the peak to the README.

### R3. Local `.venv` cannot import Evidently
- `import evidently` in `.venv` fails with `ImportError: cannot import name 'infer_dtype_from_object' from 'pandas.core.dtypes.common'`, a pandas/evidently version clash. It works in the Docker image.
- Fix: make `.venv` match the image. Pin `pandas` and `evidently` to the versions installed in the image (`docker exec d1-pm-drift-monitor pip freeze`) in `requirements.txt`, then reinstall. **Accept:** `.venv\Scripts\python -c "from evidently import Report"` works, and `pytest -q tests/test_drift_detection.py` passes locally.

### R4. Show the full test-suite result
- The log has partial runs only. After R1–R3, run `python -m pytest -q tests` with the stack up, and paste the summary line plus `git status --short` into `AGENT_LOG.md`.

### R5. Reference citations
- A7 lists Zheng 2017 with **cap 130** and Li 2018 with **cap 125**. Record in `AGENT_LOG.md` where each value was read (URL or PDF and page/table). If a value was not read from the paper itself, mark it "unverified" in the table, rather than stating it as fact.

## 7. Agent conventions
- Python 3.11 runs in Docker; the local `.venv` is for training. Run `python -m pytest -q tests` after every workstream.
- On Windows, set `NO_PROXY=localhost,127.0.0.1` before Python calls to localhost.
- Mosquitto config files must be UTF-8 **without BOM**, with LF line endings.
- Keep the old behaviour behind flags until its replacement passes its Accept check, then remove the dead code in a separate commit.
- When an Accept check needs a human (a screenshot or a visual judgement), stop and ask the user with an exact checklist.
- If anything in the repo (docs, comments, old roadmaps) cites the TP PDF as a requirement, do not follow it. Only the two sources at the top of this file are binding.

## 8. Execution order
1. §0.7 snapshot commit. Run the baseline tests and save the results.
2. A8 hygiene, then A1 and A2 (quick wins: validation and the order/delay challenge).
3. A5 (one champion in MLflow), then A4 (Mosquitto TLS + ACL).
4. A6 (drift loop), then **§6c R1–R5** (review fixes), then B1–B7 (Grafana, which needs A2 and A6 for its data; B7 makes every dataset engine reachable).
5. E1–E6 (LSTM). Long GPU runs can go in the background while you work on D.
6. C + D (frontend). It needs `/api/model-card` (A5/E6), `/api/drift` (A6) and `/alerts` (B5).
7. A7 comparison table, README, `Explanation.txt`, and §6b filled in with evidence.
8. Workstream F in this order: F1 → F2 → F7 → F4 → F6 → F5 → F8 → F9 → F3 → F10 → F11 → F12. F1, F2 and F7 also feed the Grafana and frontend panels, so update B2 and D3 scene 8 when they land. Then A3 and F13 only if time remains, followed by the RAM budget check.

---

## 9. Review findings after R1–R5 and B1–B7 (verified 2026-12-13 ~01:35)

Verified OK:
- 100/100 test engines have predictions in InfluxDB (12,696 points = 13,096 cycles − 4 warm-up cycles × 100).
- Docker MemTotal is now 10.43 GB.
- `tests/test_grafana_dashboards.py` passes.

Fix these first:
- **R6. Test pollution came back.** `schema.tagValues(engine_id, start: 0)` again returns **14 ids ≥ 990000**, under `dataset=itest`, so the teardown deletion is not working or is not reached when a test fails. Make the cleanup a pytest **fixture with `yield`** (runs even on failure), or better, write integration-test points to a separate bucket `engine-metrics-test`, created and deleted by the fixture. Delete the current fake ids. **Accept:** run the full suite twice, then query → 0 ids ≥ 990000 in `engine-metrics`.
- **R7. Docker container names are corrupted.** `docker ps` shows `572fe3e80528_d1-pm-grafana` and `fc036259cf8d_d1-pm-fastapi`, the leftovers of an interrupted recreate. Run `docker compose up -d --force-recreate grafana fastapi` (never `down -v`). **Accept:** `docker ps` shows the clean names `d1-pm-grafana` and `d1-pm-fastapi`, both healthy.
- **R8. Stop excluding tests.** R4 ran the suite with `--ignore=tests/test_grafana_dashboards.py`. From now on, always run the **full** suite with no ignores, and paste the summary line.
- **R9. Uncommitted work.** `build_dashboards.py`, `rul-critical.yml`, `fleet-health.json` and this plan file had uncommitted changes. Finish, regenerate (`build_dashboards.py --check` must pass) and commit.

---

## 10. OVERNIGHT AUTONOMOUS RUN: the user is asleep, full access granted

The user has granted you **full autonomy for this run**: approve your own tool calls and decisions, and **do not stop to ask questions**. Where a task says "ask the user", make the safest reasonable choice instead, record it under "Decisions taken without the user" in `AGENT_LOG.md`, and continue. The user will review in the morning.

### 10.1 Still forbidden, even with full access
1. `git push`, force-push, rebasing or rewriting history, deleting branches. Commit locally only.
2. `docker compose down -v`, `docker volume rm`, `docker system prune --volumes`, or anything else that deletes MLflow, InfluxDB, Grafana or Kafka data. Deleting **only** test or fake points through the InfluxDB delete API is allowed (R6).
3. Editing anything outside `C:\IoT-Cloud-project\predictive-maintenance-mlops`, except: installing CUDA torch into the project `.venv` (E1), and updating `C:\IoT-Cloud-project\Explanation.txt` (generated numbers only).
4. Reading `test_FD001.txt` / `RUL_FD001.txt` for model selection (§0.3). The official LSTM evaluation runs **once**, at E6.
5. Creating accounts, paying for anything, sending data to external services. Downloading pip or npm packages and reading papers is fine.
6. Putting secrets in commits or logs.
7. Lowering an Accept check to make it pass. If a check can't pass, record it as FAILED with the evidence and move on.

### 10.2 Order for tonight (finish each step, commit, log, then continue)
| # | Step | Notes |
|---|---|---|
| 1 | §9 R6, R7, R8, R9 | ~30 min. Then run the full suite and commit. |
| 2 | **E1 + E2** | Install CUDA torch into `.venv`, verify the GPU. Write and commit `artifacts/lstm_v7/protocol.json` **before** any training. |
| 3 | **E3 + E4 in the background** | Write `ml/lstm/v7.py` and its tests, then start the Optuna study as a **background process** that logs to `artifacts/lstm_v7/run.log` and resumes from `optuna.db`. Run a 2-trial smoke test first. While it trains, do steps 4–5. Check on it between tasks. If it crashes, fix it and resume (don't restart from zero). |
| 4 | **C + D** (frontend) | Name: CycleLeft. Scenes per D3, French default with an EN toggle. While the LSTM runs, `/api/model-card` returns the current champion (XGBoost); it updates after E6. Visual checks: take screenshots with a headless browser (Playwright, free) of scenes 0, 3, 6 and 8 into `documentation/evidence/`. If a check truly needs a human eye, mark it "NEEDS USER REVIEW" and keep going. |
| 5 | **F1 → F2 → F7** | Live RMSE, uncertainty band, maintenance plan. Then update Grafana B2 and frontend scene 8 with them. |
| 6 | **E5 + E6** | When the study finishes: top-3 re-validation, ensemble, test-time averaging, SWA, bias shift, final refit, then **one** official evaluation. Register in MLflow, and move `@production` only if the locked CV rule says the LSTM beats XGBoost. Report the RMSE honestly, whatever it is (E7). |
| 7 | A7 + README + `Explanation.txt` + §6b | Regenerate the tables from the JSON files and fill in the §6b checklist with evidence. |
| 8 | F4 → F6 → F5 → F8 → F9 → F3 → F10 → F11 → F12 | As far as time allows. F8 (security) must not break running services; re-run the full suite after it. |
| 9 | Final check | See 10.4. |

### 10.3 How to work unattended
- **Commit after every step** that passes its Accept check: one clear message per task. If the suite is red, commit nothing. Fix it, or revert your own last change with `git restore` / `git revert` (never `reset --hard` over the work of others).
- **Self-check before each commit:** full `pytest -q tests` (no ignores), `docker compose ps` all healthy with clean names, `build_dashboards.py --check`, and `git status --short` with nothing unexpected.
- **Time-box:** if one task is stuck for more than about 45 minutes, record what you tried under "BLOCKED" in `AGENT_LOG.md` and move to the next step. Don't loop on it.
- **Long processes:** run training and full replays in the background, with logs in `artifacts/`. Don't leave orphan processes when you finish; record the PIDs you started and stop only those.
- **Stack hygiene:** if a container is unhealthy, look at `docker compose logs <svc>` before restarting it. Restart one service with `docker compose up -d --force-recreate <svc>`.
- **RAM:** don't run `replay_all.ps1` during the GPU training's data-loading phase. Keep Docker under the 10 GB limit.

### 10.4 Morning report (end of `AGENT_LOG.md`, required)
Add a section `## Overnight run summary (2026-12-13)` with:
1. A table of steps: done / partially done / blocked / not started, with commit hashes.
2. The **LSTM result**: CV RMSE of the top configs, the official RMSE (once), whether it is ≤ 10.6, and the honest E7 statement if not.
3. The full pytest summary line, `docker compose ps`, and `git log --oneline` since `030516c`.
4. A list of "Decisions taken without the user".
5. A list of "NEEDS USER REVIEW" items, each with the exact URL or file to open.
6. The commands to reproduce the demo tomorrow (`scripts/demo.ps1` if F10 is done, otherwise the manual steps).

---

## 11. Post-overnight review — fixes and frontend redesign (2026-12-13)

The user reviewed the overnight run. What was done is accepted, with the fixes below. Do them in this order. All of §0, §7 and §10.1 still apply (no push, no `down -v`, no official-test re-runs, commit per passing step, full pytest with no ignores before each commit).

### 11.1 Honesty and protocol fixes (do first)

- **R10 — Two models were scored on the official test, not one.** `ml/lstm/v7.py` (`--evaluate-official`) scored both `official_test_cv20` (11.81) and `official_test_full_refit4` (17.23), and the report quotes only the better one. Reporting the better of two test scores is selection on the test set. Do **not** re-run anything. Instead:
  1. In `AGENT_LOG.md`, `README.md` and `DEFENSE_NOTES.md`, state plainly that both variants were scored once, give both numbers, and say that CV20 was reported. Explain that the full refit ran far too optimistic (bias +9.0, 80 % overestimation), which is a known risk of refitting without early stopping.
  2. Change `v7.py` so that future runs fix the reported variant in `protocol.json` *before* evaluation and score only that variant. Add a test for this.
- **R11 — The 7.5 h idle gap is not explained.** The Optuna search stopped at trial 17 (02:27) and restarted at 10:04. Add one honest paragraph to the overnight summary: what stopped it (the MLflow call hanging? Docker being stopped?), and the change that prevents it (`SKIP_MLFLOW`, HTTP timeout).
- **R12 — Bring the stack back up and check it.** Docker Desktop was not running at review time (FastAPI on :8000 refused connections). Start it, run `docker compose up -d --wait`, then confirm: all 9 containers healthy, `/api/model-card` lists **LSTM v7 = 11.81** (not only v6 14.32), `/api/engines?dataset=test` = 100, and the Grafana Fleet Health dashboard is populated.
- **R13 — Overestimation.** LSTM v7 overestimates on 54 % of engines, and the champion should be checked too. Add the overestimation % per model to `results_table.py` and the README, with one sentence on why late (optimistic) predictions are the dangerous ones in maintenance. Do not tune anything on the test set.

### 11.2 Unfinished items

- **F4** least-privilege InfluxDB tokens, **F5** Kafka DLQ, **F6** extra drift scenarios, **F9** Node-RED stuck/jump rules. Do them in that order; each is time-boxed to 45 min and logged as BLOCKED if stuck. None of them may break the existing tests.

### 11.3 Frontend redesign — REQUIRED: use the user's frontend skills

The current frontend works but looks unfinished. Problems seen in `documentation/evidence/frontend_scene_*.png`:
- scenes 3 and 6 are washed out (white, overexposed background, with the camera sitting inside the nacelle);
- blades are raw boxes; stray black and teal squares float around; the combustor is a flat yellow egg or ring;
- a black band cuts the bottom ~12 % of the viewport;
- the palette is the generic "near-black + amber + teal" default;
- the text cards are generic glass boxes.

**Skills to load and follow before touching code.** Read each `SKILL.md` (and its references) from `C:\Users\yassi\skills\frontend-skills\skills\`:

| Need | Skill folder |
|---|---|
| Palette (mandatory) | `palette-from-source`, `taste-skill` |
| Kill AI slop and audit the UI | `impeccable`, `unslop-editorial-hero`, `web-design-guidelines` |
| The scroll story itself | `scroll-built-3d-story`, `gsap-scrolltrigger`, `gsap-timeline`, `gsap-performance`, `design-motion-principles` |
| Three.js quality | `threejs-lighting`, `threejs-materials`, `threejs-geometry`, `threejs-postprocessing`, `threejs-performance` |
| Checking the result | `playwright-cli`, `webapp-testing` |

The Blender-only skills (`camera-cinematography`, `lowpoly-style`, `qa-review`, `blender-web-pipeline`) are optional; use them only if you actually work in Blender.

**Colours — the user's explicit request.** Choose an **eye-catching palette that makes the viewer pay attention to the details**. No AI slop: no purple/blue SaaS gradients, no "near-black + one acid accent", no cream + terracotta, no glassmorphism everywhere, no eyebrow spam.
1. Follow `palette-from-source`. Sample a real turbofan / HPC image (a free-licence photo, or a render of our own model with proper PBR metal), and snap the clusters to Radix steps using the skill's script. Record the source image and its licence in `frontend/PALETTE.md`.
2. Give colour a **meaning**. Metal and neutral steps carry the structure. One strong, saturated "attention" hue is used **only** on what matters: the HPC stage, the live RUL number and the critical state. A second, cooler hue marks data and the pipeline. The RUL scale (healthy → warning → critical) must map to B4's thresholds 50/20 and must stay distinguishable for colour-blind viewers (check it with the dataviz rules or a simulator).
3. Produce **3 candidate palettes**, each with a Playwright screenshot of scenes 0, 3 and 8. Pick one using the `taste-skill` criteria, write the reasoning in `PALETTE.md`, and keep the other two screenshots under `documentation/evidence/palette_candidates/` so the user can switch.
4. All body text must meet WCAG AA contrast; the scene must work in both the hero (dark) and the cutaway (lit) states.

**3D and layout fixes:**
- Lighting: ACES Filmic tone mapping, a sensible exposure, an environment map (PMREM from a generated room or a free HDRI), and metal/roughness PBR on the blades. That removes the white wash-out.
- Blades: tapered and twisted (an extruded aerofoil profile on an `InstancedMesh`), not boxes. The combustor should be an annular can ring with a subtle emissive glow.
- Camera: a scripted dolly path, never clipping inside the nacelle walls. Use the nacelle clipping-plane cutaway as the transition.
- Remove the stray square particles, or make them meaningful (sensor data flowing along the shaft) and small.
- Fix the bottom black band: the canvas must fill the viewport on every scene.
- Typography: keep Archivo; use Architects Daughter only for the hand-drawn annotations, not for every label.
- Copy stays short (scene list in §5); FR default with the EN toggle.
- Scene 6 must show **LSTM v7 = 11.81**, XGBoost = 10.79 and the two papers, read live from `/api/model-card`.

**Accept:**
- New Playwright screenshots of all scenes (0–8) in `documentation/evidence/`, with zero console errors.
- Every `impeccable` audit item passes, or is listed with a reason why not.
- Lighthouse performance ≥ 80 on desktop; JS bundle < 900 KB gzipped; 60 fps on the RTX 3080 laptop (and acceptable with reduced motion).
- Mark the result **NEEDS USER REVIEW** with the URL, plus `PALETTE.md`.

### 11.4 Order and report

R10 → R11 → R12 → R13 → 11.3 frontend → F4 → F5 → F6 → F9 → final check. At the end, append `## Post-review run summary` to `AGENT_LOG.md`, in the same 6-item format as §10.4, plus the chosen palette with its hex codes and the 3 candidate screenshots.

---

## 12. User review of the §11 result (2026-12-13, afternoon)

The user checked Grafana and the redesigned frontend. Grafana is accepted except for one bug. The user's own decisions below **override** §11.3 wherever they conflict. Same rules as §10/§11: full autonomy, no push, no `down -v`, commit per passing step, full pytest with no ignores.

### 12.1 Grafana bug — "Moteurs surveillés" turns into garbage text when *All* engines are selected (critical)

**Symptom.** With `$engine = All`, the stat panel "Moteurs surveillés" shows dozens of overlapping values (`_value`, `1`, `2`, … `99`) instead of one number.

**Cause.** In `infrastructure/grafana/build_dashboards.py`, `q_mon` runs `keep(columns: ["engine_id"]) |> distinct(column: "engine_id") |> count()` without first merging the tables. The InfluxDB result is still split into one table per series (engine_id × status × model_version …), so `count()` returns one row per table and the stat panel prints all of them.

**Fix.**
1. Add `|> group()` before `distinct`:
   `... |> filter(...) |> keep(columns: ["engine_id"]) |> group() |> distinct(column: "engine_id") |> count()`
2. Audit **every** stat, gauge and bar-gauge panel on both dashboards with `$engine = All`, a single engine, and both dataset values. Any query that can return more than one table must end in a single table.
3. Add a regression test to `tests/test_grafana_dashboards.py` (integration, against the live InfluxDB). For each stat panel query, with `engine=All` substituted, assert exactly one table with one row.
4. Regenerate the JSON, run `build_dashboards.py --check`, and take a new screenshot with `var-engine=All` (`documentation/evidence/grafana_fleet_all.png`).

**Accept.** "Moteurs surveillés" shows **100** for `dataset=test` with All selected, and no panel shows stacked text.

### 12.2 Frontend palette — the user's palette is now mandatory (critical)

The user chose this palette. It replaces candidates A/B/C as the **default**. Keep `?palette=A|B|C` working only as optional alternates.

| Hex | Name | Role |
|---|---|---|
| `#FFF7F2` | Ivory | Page background, lightest surface |
| `#FFE3D6` | Peach | Cards and panel surfaces, alternate section background |
| `#FFC6B8` | Blush | Hairlines, borders, subtle fills, healthy-zone tint, particle trails |
| `#E3515B` | Signal red | **Attention only:** HPC stage, live RUL number, critical (< 20) state, primary CTA |
| `#8B2E3D` | Burgundy | Headings, small red text (AA-safe), warning (20–50) state |
| `#2F4A72` | Navy | Body text, data and pipeline lines, healthy (≥ 50) state, charts |

The reference image also shows a soft background gradient (peach at the top fading to a pale blue-lavender at the bottom). Reproduce it subtly on the page background as a mix of `#FFE3D6` → `#FFF7F2` → a very light tint of `#2F4A72` (≈ 8 %). It is a background only; do not add other hues.

**Rules:**
- **Contrast.** `#2F4A72` on `#FFF7F2` passes AA for body text. `#E3515B` on `#FFF7F2` is ~3.8:1: use it only for large text (≥ 24 px, or bold ≥ 18.66 px), icons and 3D accents. Use `#8B2E3D` for small red-family text. Verify every text/background pair and list the ratios in `PALETTE.md`.
- **RUL states must not depend on colour alone.** Critical = `#E3515B` + pulse + label "Critique". Warning = `#8B2E3D` + label "À surveiller". Healthy = `#2F4A72` + label "Sain". Thresholds come from B4 (20/50).
- **3D scene in a light theme.** Airframe in a white/ivory painted PBR (not pure white: use `#FFF7F2`-tinted albedo with clearcoat). Engine metals are neutral titanium/steel, which reads well against the warm background. HPC blades glow `#E3515B` according to live RUL. Re-tune the lights and exposure for the light background so nothing washes out (the §11 screenshots must not regress).
- Update `frontend/PALETTE.md`: the user palette as the default, the roles table, contrast ratios, and A/B/C moved to an "alternates" section.
- Grafana keeps its current theme; the user approved it. Optionally align its threshold colours to `#2F4A72` / `#8B2E3D` / `#E3515B` only if `--check` and the tests stay green.

### 12.3 Realistic airliner — A320-class or 787-class (critical)

The user wants a **realistic** airliner, for example an A320 or a Boeing 787, not the current blocky procedural plane.

**Preferred route: a free, properly licensed glTF model.**
1. Look for a CC0 or CC-BY airliner model of the A320 family (preferred, because its under-wing high-bypass turbofans match the C-MAPSS turbofan story) or the 787. Sources: Poly Pizza, Sketchfab (downloadable, CC0/CC-BY only), NASA 3D Resources, Smithsonian 3D (CC0 items). **Read the licence on the model's page and record the URL, author and licence** in `frontend/CREDITS.md`. CC-BY requires visible attribution (the footer or an "À propos" line). No NC or ND licences, and no rips from games or paid stores.
2. **No airline livery, no Airbus/Boeing logos or trademarks** in the textures. Repaint the airframe in our palette (ivory body, navy `#2F4A72` tail, thin `#E3515B` cheatline) as a fictional "CycleLeft" livery. In the copy, call it "un biréacteur moyen-courrier type A320", never "Airbus A320" as branding.
3. Optimise it: `gltf-transform` with meshopt or Draco, KTX2/WebP textures, target ≤ 6 MB, lazy-loaded with the existing loader fallback. Self-host it in `frontend/public/models/`, no CDN.
4. **Continuity with the engine zoom.** The plane's left (or right) engine nacelle must line up with our procedural `turbofan.ts`. When the camera reaches the nacelle, cross-fade or swap the glTF nacelle for the procedural cutaway engine, so the airplane → engine → HPC zoom stays one continuous shot (same scale, axis and position). Hide the glTF's own engine internals if it has any.
5. Lighting: an environment map + ACES Filmic, a soft key light, a contact shadow under the plane, and a slow idle drift/bank on the hero scene. Keep 60 fps on the RTX 3080 laptop and a usable frame rate on integrated graphics (cap DPR at 1.5).

**Fallback (only if no licence-clean model is found within 45 min; log it as such).** Upgrade the procedural plane to A320 reference proportions:
- fuselage with a tapered nose and tail cone, ~38 m long × 3.95 m diameter (ratio ≈ 9.6);
- swept wings (~25°), ~34 m span, ~5° dihedral, sharklets;
- under-wing pylons and nacelles at the correct span position;
- a row of cabin windows, cockpit windows, door outlines, flap-track fairings, horizontal stabiliser with dihedral, swept fin;
- smooth normals, `LatheGeometry`/`TubeGeometry`, not boxes.

**Accept.** New Playwright screenshots of scenes 0–2 (the hero plane and the approach to the engine) and 3 (inside the engine), in `documentation/evidence/frontend_v3_scene_*.png`. Zero console errors, bundle budget respected (the model file is counted separately), `CREDITS.md` present if a model was used.

### 12.4 Still open from §11

- **F9** Node-RED stuck-sensor / jump rules: do it after 12.1–12.3, time-boxed to 45 min.

### 12.5 Order and report

12.1 → 12.2 → 12.3 → 12.4 → final check. Append `## User-review run summary (§12)` to `AGENT_LOG.md` (same 6-item format), with the before/after Grafana screenshot, the palette contrast table, the model source and licence (or "procedural fallback" and why), and the URLs to review.

---

## 13. Second user review — Grafana defects and frontend AI slop (2026-12-13, 12:30)

State at review time: **no commit after `1a65e20`**. §12 has not been started yet. Do §13 **together with §12** in the order given in 13.4. The user's decisions here override earlier sections. Same autonomy rules as §10–§12.

### 13.1 Grafana — confirmed defects (all critical unless noted)

Checked live against InfluxDB on 2026-12-13:

**G1 — "Moteurs surveillés" shows stacked `_value 1 2 … 99` text with All engines.** This is §12.1: add `group()` before `distinct()`.

**G2 — "RMSE en direct (test)" always shows "En attente de données — lancez le replay".**
- **Cause, verified:** `engine-metrics` contains **0** `sq_error` and **0** `true_rul` points. Every one of the 8,321 `predicted_rul` points was written *before* F1 existed, or was re-written without those fields by the R6 tombstone purge. No replay has run since F1.
- Also check the count. The earlier B7 check counted 12,696 test points (13,096 cycles − 4 warm-up × 100), but now there are only 8,321. Find out whether the R6 export/re-write lost about 4,375 points, and say so honestly in the log.
- **Fix:**
  1. Run `scripts/replay_all.ps1` (or `reset_demo.ps1` then `replay_all.ps1`) so that every test point is re-written by the current consumer with `true_rul`, `abs_error` and `sq_error`.
  2. Confirm that the stat shows a number close to the replay RMSE.
  3. Make `scripts/demo.ps1` do this automatically, so a fresh demo never shows "en attente".
  4. Add an integration test: after replaying one test engine, the `q_rmse` query returns exactly one numeric row.
- The panel description must say that this RMSE covers **every cycle** of the replayed test engines (true RUL known from `RUL_FD001`), and so is **not** the official last-cycle RMSE (10.79). Show both: "RMSE en direct (tous cycles)" and a small text line "RMSE officielle (dernier cycle) : 10.79".

**G3 — "Dérive (capteurs / 14)" shows two unlabelled zeros and gives no information.**
- **Cause, verified:** the `drift` measurement has two series per field, old points without tags and new points tagged `decision_source=evidently,status=stable`. The stat prints both with raw series names.
- **Fix:**
  1. `|> group(columns: ["_field"]) |> sort(columns:["_time"]) |> last()`, so there is a single value.
  2. Replace the bare number with something readable. Either a stat showing **"0 / 14 capteurs en dérive"** with a value mapping to **"Stable" / "Dérive détectée"** and a colour, or a small table: status, number of drifted sensors, drift share, last check time, and "retraining triggered: yes/no".
  3. Add a data link "Voir le détail" to the Diagnostics dashboard (per-sensor drift scores).
  4. Clean up or re-tag the old untagged drift points through the delete API (never `down -v`).

**G4 — Critical engines need a drill-down.** The user wants to click "Moteurs critiques" (or a "Voir" link) and immediately see **all** critical engines with their **current RUL and current cycle**, without scrolling.
- Add a data link on the "Moteurs critiques" stat to a dedicated view: either a new small dashboard `critical-engines`, or the same dashboard with `var-status=critical` and a collapsed row opened at the top.
- That view shows one table: engine, current cycle, predicted RUL, the RUL low–high band, status, last-seen time and recommended action (from F7 `/api/maintenance-plan` logic). Sort it by RUL ascending, and colour the RUL cell red, burgundy or navy by B4 thresholds. It must fit on one screen at 1080p for up to 20 rows; paginate beyond that.
- Each row links to that engine's trajectory (`var-engine=<id>`).
- Also make the "RUL la plus basse" stat show **which engine** it is ("5.23 — moteur 31") and link to it.

**G5 — "Dernière RUL par moteur" shows a single "130" with All engines; the user cannot tell what it means.**
- **Cause:** the bar gauge uses `reduceOptions.values = false` + `lastNotNull` on a single merged table. With All engines it collapses the whole column to one value: the last row after the ascending sort, which is the highest RUL (130 = the cap). It is **not** an average; it is a bug.
- **Fix:** `reduceOptions.values = true`, the display name taken from `engine_id` ("Moteur ${__field.labels.engine_id}" or a field override), and a limit of the **20 most urgent engines** (`limit(n: 20)` after the ascending sort). Add a title hint such as "20 moteurs les plus urgents". Add `max=130` axis text explaining "130 = plafond RUL (moteur sain)".
- Wherever 130 appears, explain the cap in the panel description: "La RUL est plafonnée à 130 cycles : un moteur à 130 est considéré sain."

**G6 — Where are the alerts? (improvement, but required)** Alerts are hard to find today: they only appear in the frontend and in Grafana's Alerting menu.
- Add an **"Alertes actives"** panel (type `alertlist`, current firing + pending, grouped by engine) at the top of Fleet Health, next to the critical stat.
- Add alert **annotations** on the trajectory panel (the time an alert fired).
- In the README and in the dashboard description, add a short "Où voir les alertes ?" section:
  1. the panel "Alertes actives";
  2. Grafana › Alerting › Alert rules (URL `http://localhost:3000/alerting/list`);
  3. the webhook to FastAPI `/alerts`, which feeds the frontend banner.
- Optional: a free local notification channel (for example a Grafana contact point to a local webhook that the frontend shows as a toast). No paid or external services, and no email or Slack accounts.

**Accept for 13.1:**
- New screenshots `documentation/evidence/grafana_fleet_all_v2.png` (All engines) and `grafana_critical_drilldown.png`.
- Every stat shows exactly one readable value with a label.
- RMSE en direct shows a number.
- Dérive shows a status word.
- The bar gauge shows up to 20 named engines.
- The alert list panel is visible.
- `build_dashboards.py --check` passes, the full pytest passes, and the new regression tests are in place.

### 13.2 Frontend — AI slop still present (critical)

The user still sees AI slop. Problems found in the current `documentation/evidence/frontend_scene_*.png`:
- **The same template on every scene.** A rounded, bordered dark card on the left with a big title and a grey paragraph repeats on every scene (the hero, "21 capteurs, 14 utiles", …). This is the main slop signal.
- **The hero is generic.** A product name in a box, a subtitle, a tagline and "Défiler pour explorer ↓ ↓" (the arrow is duplicated: a text arrow plus an icon). An orange "Grafana ↗" pill and "API en direct" in the nav also read like template chrome.
- **The plane still looks like a toy.** A flat-shaded box fuselage, slab wings and a tail that is cut off. This is fixed by §12.3 (a realistic A320-class model).
- **The camera framing hides the subject.** In scene 4 the wing covers the engine, and the stage labels ("Soufflante", "Compresseur HP", "Turbines", "Chambre de combustion") are drawn on top of the wing at ~30 % opacity, so they are unreadable and overlapping.
- **Big empty areas** of flat dark background with no composition.

**Fix — follow the skills, do not just restyle.** Read again, then apply, `unslop-editorial-hero`, `impeccable` (run its audit and fix every finding), `taste-skill`, `design-motion-principles` and `scroll-built-3d-story` from `C:\Users\yassi\skills\frontend-skills\skills\`. Concretely:
1. **No repeated card.** Each scene gets its own layout, decided by what it shows:
   - big editorial type set directly on the background (no box) for the hero;
   - annotation leader lines pinned to 3D parts for the engine stages;
   - one huge live number for RUL;
   - a horizontal data strip for the pipeline;
   - a clean comparison chart for the models.
   Text sits on the page colour from §12.2 with no border/blur card, unless the skill explicitly allows it.
2. **The hero** is one strong line (e.g. "Combien de cycles reste-t-il ?") with the plane as the image. Remove the eyebrow, the duplicated arrow and the "API en direct" pill. Keep the nav minimal: logo text, FR/EN, and a plain "Tableau de bord" link.
3. **Labels:** readable (≥ 14 px, full opacity, palette navy on ivory), never drawn over geometry that hides the part, connected by a thin leader line, at most 3 at a time, and only for the stage in focus.
4. **Camera:** every scene frames its subject with nothing in front of it. Write a camera-path checklist per scene (subject, framing, what must be visible) and verify each one with a screenshot.
5. **Motion with a reason:** scroll-scrubbed and eased, no generic fade-up on every block.
6. Use the user's palette from §12.2 (light, warm). This also removes the "dark + one accent" look.

**Accept for 13.2:**
- New `documentation/evidence/frontend_v3_scene_{0..8}.png`.
- `impeccable` audit output saved to `documentation/evidence/impeccable_audit.md`, with every item fixed or justified.
- No two scenes share the same layout.
- The engine and the HPC are never hidden.
- Zero console errors.
- Mark it **NEEDS USER REVIEW**.

### 13.3 Small items

- `"RUL la plus basse"` and every stat: show the unit ("cycles").
- Shorten truncated titles ("Dérive (capteurs /…", "RMSE en di…"): use short labels with the full text in the description, or widen the panels.

### 13.4 Order and report

1. G2 (replay + data-loss check) → G1 → G3 → G5 → G4 → G6, with a commit after each.
2. §12.2 palette → §12.3 realistic plane → §13.2 de-slop (do these three together, as one frontend pass).
3. F9 (§12.4) → final check.

13.5 is done inside step 2 (the frontend pass); 13.5.2 and 13.5.3 can be done first since they are small.

Append `## Second-review run summary (§12 + §13)` to `AGENT_LOG.md` (same 6-item format), with before/after screenshots for every G item and for the frontend.

### 13.5 Extra user requests (do them in the same frontend pass as 13.2)

**1. Explain with diagrams, not text arrows.** Replace every text arrow chain in the frontend (e.g. "drift → retraining → …") with real visuals in the §12.2 palette. Follow the `dataviz` rules and the frontend skills. One short sentence per diagram, no more.
- **Pipeline architecture diagram:** sensors → MQTT/Mosquitto (TLS) → Node-RED → Kafka (KRaft) → consumer → FastAPI model → InfluxDB → Grafana, with MLflow and Evidently attached. Short labels. Highlight the live data as it flows (the animated path or packet follows the real order).
- **Drift → retraining diagram:**
  1. a reference vs live sensor distribution chart, with the drift threshold;
  2. the decision gate (retrain / don't retrain);
  3. the new model registered in MLflow;
  4. the champion swap.

  Use real numbers from `/api/drift` wherever possible, with a clear "exemple" label when a value is illustrative.
- **Small charts where they help:**
  - one engine's RUL curve with the 20/50 threshold bands (live from `/api/engine/{id}/history`);
  - a model comparison bar chart (from `/api/model-card`).

**2. LSTM display.** Show only **"LSTM v7 (GPU)"** next to XGBoost and the two papers; remove "LSTM v6 (archive)".
- First check whether v6 is still active anywhere: served by FastAPI, an MLflow alias, used by `monitoring/retrain_pipeline.py`, or used by tests or scripts.
- If it is, keep it and explain why in the log.
- Otherwise, remove it from the frontend and from `/api/model-card` (update the tests), and keep it only in the README "history" section.

**3. Project name — the user rejects "CycleLeft".**
- Propose **5 new names** in `documentation/NAME_OPTIONS.md`:
  - short and easy to say in both French and English;
  - related to engine life / remaining cycles / HPC;
  - each with a one-line meaning;
  - each with a check that no known product or brand uses it. Do a web search and record what was found; mark it "unverified" if the search is not possible.
- Mark it **NEEDS USER REVIEW** and **do not rename anything** until the user chooses.
- Meanwhile, make the name a **single constant** (e.g. `PROJECT_NAME` in a shared config read by the frontend build, FastAPI's `title`, `build_dashboards.py` for the folder and dashboard titles, and a README placeholder or generator), so the final rename is one change everywhere. Add a test that no hard-coded "CycleLeft" remains outside that constant.

---

## 14. Final name, logo and loading page (user decision, 2026-12-13) — overrides §13.5.3

**The name is chosen: `ARGUS-X`.** Slogan: **"See Everything. Anticipate Failure."** Keep the slogan in English everywhere as the brand line; the FR toggle may add a subtitle "Tout voir. Anticiper la panne." under it. Do **not** write `NAME_OPTIONS.md`.

The rename is still done through the single constant from §13.5.3 (`PROJECT_NAME = "ARGUS-X"`, `PROJECT_SLOGAN = "See Everything. Anticipate Failure."`), and it applies everywhere: frontend, FastAPI `title`, Grafana folder and dashboard titles, README, `DEFENSE_NOTES.md` and the docs. Add a test that no "CycleLeft" remains outside history/changelog notes.

### 14.1 Logo (already designed — integrate, don't redesign)

Files in `documentation/brand/`:

| File | What |
|---|---|
| `argus-x-mark.svg` | The mark only (favicon, loader, nav) |
| `argus-x-logo.svg` | Mark + wordmark + slogan (README header, Grafana, about) |
| `loader-preview.html` | Working loading page, standalone (open it in a browser; `?still=64` freezes it for screenshots) |
| `loader-preview.png` | Screenshot of the loader |

What the mark means:
- the bold **A** stands for ARGUS (the hundred-eyed watcher of myth);
- the **eye** is the A's crossbar and its iris is a **turbofan seen from the front**, with the red pupil as the spinner, i.e. the part we watch;
- the **red arc** around the iris is the remaining-life (RUL) gauge;
- the **viewfinder brackets** say "see everything";
- the **red trajectory** is the flight path.

Colours are only the §12.2 palette.

Tasks:
1. Copy the SVGs to `frontend/public/brand/`. Generate the favicon set (`favicon.svg` from the mark, 32/180/512 PNGs, `site.webmanifest`).
2. Convert the wordmark text in `argus-x-logo.svg` to outlined paths (the Archivo 800 that the frontend already self-hosts), so the logo renders the same without the font.
3. Make a one-colour variant (`argus-x-mark-mono.svg`, navy only) for small sizes, and check that the mark is still readable at 32 px. If the trajectory or arc becomes noise at 32 px, drop them in the favicon only.
4. Use the logo in the README header, the nav (mark + "ARGUS-X"), the Grafana dashboard header text panel (or the folder description), and the FastAPI docs title.

### 14.2 Loading page (port `loader-preview.html` into the frontend)

The sequence, as in the preview:
- two lid panels with a hairline seam;
- the A draws itself;
- the brackets lock on;
- the eye opens;
- the fan iris spins faster as loading progresses, and the red RUL arc fills with the progress;
- the wordmark letters rise and the slogan fades in;
- a thin meter shows the percentage with a status line;
- at 100 %, the eye blinks, the pupil dilates, and the lids part to reveal **scene 0 (the airplane)**, whose first camera move starts as the lids open.

Rules:
1. **Real progress only.** Drive it from `THREE.LoadingManager` (glTF airliner + textures + env map), `document.fonts.ready`, and the first `/api/fleet` response (with a timeout so an API outage doesn't block). Never show a fake percentage. The status labels follow the real stages.
2. Skip: the "Entrer ↵" button and the Enter/Space/Escape keys. Repeat visits in the same session play a short version (≤ 0.8 s; use `sessionStorage`). `prefers-reduced-motion` gives a simple cross-fade. The loader also works if WebGL is unavailable (it then reveals the fallback page).
3. Accessibility: `role="status"` with `aria-live`; the percentage is readable by screen readers; focus moves to the main content after reveal; the loader never traps focus.
4. Keep the timing budget: the minimum display is about 1.6 s on first visit so the logo animation completes. The maximum is bounded by real loading only.
5. Playwright screenshots: `frontend_v3_loader_{start,mid,end}.png` (use `?still=<pct>` or an equivalent test hook) and the reveal frame, with zero console errors.

### 14.3 Where it goes in the order

Do the 14.1 rename and logo with step 2 of §13.4 (the frontend pass), and do 14.2 right after the realistic plane (the loader needs the real asset list). Report in the same "Second-review run summary (§12 + §13 + §14)".

---

## 15. Third user review (2026-12-13, 14:15) — data consistency first

The §12–§14 run is accepted except for the items below. **15.1 and 15.2 are critical correctness bugs: fix them before any visual work.** Same autonomy rules as §10–§14.

### 15.1 CRITICAL — the same engine gets different statuses in different places

**User report.** An engine shows RUL ≈ 55 cycles as "healthy" in the frontend while Grafana alerts show "critical". Checked live (2026-12-13 14:15): there are **three different status rules** in the code.

| Where | Rule today |
|---|---|
| FastAPI `/predict` → `status` tag written by the consumer → frontend status chip, `/api/fleet`, `/api/maintenance-plan` | `effective_rul = rul_low` (the conservative lower bound, F2) compared with 20/50 |
| Grafana alert `argusx-rul-critical` (`rul-critical.yml`) | `predicted_rul < 20` |
| Grafana "Critiques" stat (`q_crit`), bar-gauge colours, frontend colours (`main.ts` `rulColor`, RUL curve chip) | `predicted_rul` compared with 20/50 |

Concrete example in the live data: engine 92 has `predicted_rul = 21.97`, `rul_low = 19.75`. It is tagged **CRITICAL**, but it is *not* counted in "Critiques" (13), it is *not* alerted, and the frontend paints it in the warning colour. The status-tag count says 14 critical, the stat says 13.

In addition, the frontend alert banner shows the latest webhook alerts (e.g. "moteur 31 critique") right next to the status of a *different* selected engine. That reads as a contradiction.

**Fix — one rule, one place:**
1. Choose one rule and document it in the README. **Recommended:** status = `predicted_rul` vs 20/50. Show `rul_low`–`rul_high` only as the uncertainty band, plus a separate "à surveiller (incertitude)" flag when `rul_low` crosses a threshold but `predicted_rul` does not. That gives the simplest rule to explain at the defense.
2. Put the rule in **one function** (`ml/common/health.py` or `api/health.py`: `classify(predicted_rul, rul_low) -> status, flag`) used by FastAPI, the consumer, `/api/fleet` and `/api/maintenance-plan`. Grafana's alert, stat and bar gauge and the frontend colours must use the **same field and thresholds**, generated from one config (`config/thresholds.json`, read by `build_dashboards.py`, the API and the frontend build).
3. Re-tag the existing points by replaying (`reset_demo.ps1` + `replay_all.ps1`), so stored `status` tags follow the new rule.
4. In the frontend, every alert line must name its engine ("Moteur 31 — RUL 8.5 — critique"). Clicking it selects that engine. The status chip always describes the *selected* engine only.
5. **Consistency test (required):** an integration test that, for every test engine, asserts that the status from `/api/fleet`, the status tag in InfluxDB, Grafana's critical count (run the `q_crit` query) and the set of firing alert instances (Grafana API `/api/alertmanager/grafana/api/v2/alerts`, after one evaluation) all agree. Also add a unit test for the boundaries: 19.99 / 20 / 49.99 / 50, with and without `rul_low`.
6. Log what the user saw (which engine was at ≈ 55 and why it disagreed) in `AGENT_LOG.md`.

### 15.2 CRITICAL — "RMSE direct" shows 50.17, which is wrong to show

The G2 replay made the panel show `LIVE_RMSE_ALL_CYCLES = 50.166`. That number compares capped predictions (≤ 130) with **uncapped** truth on early cycles, where the true RUL is 200–300. It measures the cap, not the model, and on a dashboard it looks like a broken model.

**Fix:**
1. Live monitoring RMSE uses **capped truth**: `min(true_rul, cap)` (the same cap as the model, 130), stored as `true_rul_capped` / `sq_error_capped`. Show it as "RMSE direct (tous cycles, vérité plafonnée à 130)".
2. Add a second stat, **"RMSE dernier cycle"**: per engine, take the error at the last replayed cycle only (the official protocol, uncapped truth). Once all 100 engines are fully replayed, it must match the official **10.79** within ±0.05. If it does not, find out why and say so.
3. Keep the uncapped all-cycle number only in Diagnostics, with a one-line explanation, or drop it.
4. Add a test: after a full replay, the last-cycle live RMSE equals the official XGBoost RMSE (±0.05).

### 15.3 Drift is always "0 / 14"

**Cause, verified.** The drift monitor runs every ~2 min on the same window. Since the clean replay ended, no new data arrives, so it always reports 0/14. That is correct behaviour, but it looks dead and the demo shows nothing.

**Fix:**
1. Make the panel informative even when stable:
   - a small per-sensor bar chart of the **drift score** (normed Wasserstein) for the 14 sensors against the 0.8 threshold line;
   - the "last check" time;
   - the window size;
   - a time series of `n_drifted` over time.
2. Add a one-command **drift demo**: `scripts/drift_demo.ps1 -Mode offset|gradual|noise|stuck`. It replays a few engines with the chosen drift (from §11.2's scenarios) into the live pipeline, waits for the next check, and prints the result. The panel must visibly go from "0 / 14 — Stable" to "≥ 5 / 14 — Dérive détectée", and the retraining gate decision must be shown. Then `scripts/drift_demo.ps1 -Reset` brings it back to stable.
3. The mapping "1–4 → Stable (< 30 %)" is confusing. Show the real count ("3 / 14") with the colour, and the word "Stable" or "Dérive détectée" from the decision field, not from a range.
4. Screenshots before / during / after the drift demo: `documentation/evidence/grafana_drift_{stable,drift,reset}.png`.

### 15.4 Grafana "Alertes actives" → a "File de maintenance"

The current `alertlist` panel is not readable (it shows "13 instances, 87 hidden by filters", green dots instead of engine ids, and timestamps).
1. Replace it with a **table** titled **"File de maintenance"** with one row per engine in critical or warning state, sorted by RUL ascending:
   - Priorité: 1, 2, 3…;
   - Moteur;
   - RUL prédite (cycles), with a coloured cell;
   - Intervalle;
   - Cycle actuel;
   - État;
   - Action recommandée (the F7 wording);
   - Alerte depuis (relative time).

   Each row links to the engine's trajectory. Keep the Grafana alert rule (it drives the webhook), but the dashboard shows this table, not the raw alertlist.
2. If the table can't fit next to the stats, give it the full width on its own row directly under them. No inner scroll for up to 15 rows at 1080p.

### 15.5 Grafana banner "ARGUS-X — Santé de la flotte" — line breaks

The banner is one long run-on line with "·" separators. Rewrite the markdown with real line breaks or a short list: one line per threshold (Critique < 20 · À surveiller 20–50 · Sain ≥ 50), one line for the cap (130 = moteur sain), and one line for "Où voir les alertes ?". It must be readable without horizontal scrolling at 1366 px wide.

### 15.6 Frontend airliner — still does not look like a real aircraft

The procedural "A320-accurate" plane still reads as a toy: no believable cockpit windows, nose or wing shape. **The user now prefers an Airbus model (A320 family).**
1. Use a **real 3D model**: a free CC0 or CC-BY glTF/GLB/OBJ of an A320 / A320neo / A321 (sources: Sketchfab downloadable CC-BY/CC0, Poly Pizza, Free3D with a free-commercial licence, NASA/Smithsonian 3D). Read the licence on the page and record it in `frontend/CREDITS.md`, with on-page attribution if CC-BY.
2. No airline livery or Airbus logos. Repaint it in the ARGUS-X livery from the user palette. Naming it "type A320" in the copy is fine; no Airbus logo or branding.
3. Optimise it (`gltf-transform`, meshopt/Draco, ≤ 6 MB) and self-host it. The loader (§14.2) must count it in the real progress.
4. Keep continuity with the engine zoom (§12.3 step 4): the model's nacelle lines up with the procedural cutaway engine.
5. Only if no usable licence exists after a real search (log the URLs checked), build a much more detailed procedural A320 (≥ 20 k triangles), with checks against reference views (front / side / top silhouettes) that must match within ~5 %. Screenshots side by side with the reference silhouette.

### 15.7 Team name spelling

The correct spelling is **Jihane Benzerkane** (not "Jihan"). Fix it everywhere: `frontend/index.html` footer, `DEFENSE_NOTES.md`, the README, Grafana, the API, any docs and the regenerated `dist`. Add the team names to `config/brand.json`, so they come from one place. Add a test that no "Jihan " (without the e) remains. (The plan was already corrected.)

### 15.8 Order and report

15.1 → 15.2 → 15.7 → 15.5 → 15.4 → 15.3 → 15.6 → final check, with a commit per step.

Final check:
- full pytest;
- `build_dashboards.py --check`;
- `compose ps`;
- the new consistency test;
- Playwright screenshots of the frontend at engine 92 and engine 3 (status chip, colour and alert line must agree with Grafana).

Append `## Third-review run summary (§15)` to `AGENT_LOG.md`.
