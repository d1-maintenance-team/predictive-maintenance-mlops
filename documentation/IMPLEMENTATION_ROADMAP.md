> Historical plan. Current work is recorded in ROADMAP_D1_SOL_TERRA.md and ROADMAP_LSTM_FD001.md.

# Implementation Roadmap

This roadmap prioritizes scientifically valid and reproducible evaluation before infrastructure integration. The XGBoost and LSTM workstreams must share the evaluation contract described below.

## Shared evaluation contract

- Dataset: NASA C-MAPSS FD001; raw train engines for development, supplied official test trajectories and `RUL_FD001.txt` for one final evaluation only.
- Development split: fixed, persisted engine-level split (suggested 80/20 with seed 42). No engine is shared across train and validation.
- Targets: choose uncapped or capped-at-125 RUL once, document it, and apply identically to both models. Report the choice and target distribution.
- Validation: report both all-cycle held-out metrics and one-final-observed-cycle-per-engine metrics. Use the latter for closest protocol parity with official test.
- Features/observations: only current and earlier observations within the same engine. At official test time, score the final supplied row per engine.
- Metrics: RMSE, MAE, and NASA score `sum(exp(-e/13)-1 for e<0; exp(e/10)-1 for e>=0)`, where `e = prediction - truth`; state clipping policy separately.
- Test set: evaluate once after model and hyperparameters are frozen. No test-driven selection.

## Phases

| Phase | Dependencies | Deliverables | Validation / exit criteria |
|---|---|---|---|
| 0. Audit and protocol agreement | Existing repository | `documentation/PROJECT_AUDIT.md`; this roadmap; agreed shared evaluation contract | Audit findings refer to inspected code/artifacts; pre-existing user changes and artifacts preserved. LSTM owner confirms the shared split/target/metrics before direct comparison. |
| 1. Reliable data and feature pipeline | Phase 0 | Validated FD001 loader; explicit schema and quality checks; train-only preprocessing where needed; reproducible engine split; target builder; causal per-engine window/feature functions; versioned feature schema | Tests for sorted cycles, duplicate/missing values, no cross-engine windows, no future dependence, target boundaries, and train/validation disjoint IDs. Same transforms operate in batch and event-state inference. |
| 2. XGBoost baseline hardening | Phase 1 | Reusable estimator config; safe model bundle (model + feature schema + preprocessing + run metadata); batch and per-engine inference API; baseline metrics and timings | Load artifact in fresh process; stable predictions; explicit feature validation; no notebook requirement; validate engine-to-label alignment. Preserve old model under a distinct legacy name before any replacement. |
| 3. Evaluation and diagnostics | Phase 2 | RMSE/MAE/NASA score; validation all-cycle and final-cycle scores; official test report; actual-vs-predicted, residual, per-engine, and feature-importance plots; latency report | Metric unit checks; exact row/engine matching; reproducible report generated from frozen predictions; training and inference timing measured separately. |
| 4. Feature influence study | Phase 3 | Controlled ablations: cycle on/off, settings, raw selected sensors, rolling means/stds, and normalization/condition adjustment variants | One factor/group changed at a time, same split and estimator budget; report validation final-cycle and all-cycle metrics plus complexity/timing; test untouched. |
| 5. Hyperparameter optimization | Phase 4 | Small bounded search (e.g. randomized/Bayesian search) with fixed folds/split, run manifest and selected parameters | Selection by agreed validation metric; repeat best configuration with fixed seed; log search space, trials, duration and validation scores; official test remains unseen. |
| 6. MLflow tracking and model registration | Phase 5 | MLflow runs logging code/data fingerprints, parameters, metrics, plots and bundle; registered model with aliases/version metadata | Re-open logged model by URI and reproduce predictions; registry records model version, feature contract, target semantics and evaluation run. Local tracking backend is sufficient initially. |
| 7. LSTM comparison | Phases 1-6 and LSTM implementation | Shared regression comparison report | Both models use same engine split, target cap, validation endpoints and official test protocol; list any architecture-specific inputs separately. |
| 8. Serving integration | Phase 2; streaming owner work | Thin inference adapter usable by FastAPI and Kafka consumer; event-to-window contract and typed output | Batch/file and event-state predictions agree at matching cycles; duplicate, late and out-of-order events have explicit behavior; inference latency measured. Avoid modifying infrastructure outside the XGBoost integration boundary. |
| 9. Drift and retraining demo | Phases 6 and 8; monitoring owner work | Drift reference/current datasets, report, controlled simulated drift and gated retraining/promotion workflow | Drift is detected under seeded shift and not incorrectly treated as proof of performance loss; retrained model is evaluated on held-out data before promotion; complete lineage retained. |

## Immediate next implementation sequence

1. Agree the shared RUL cap and validation endpoint protocol with the LSTM workstream.
2. Harden common FD001 ingestion/labels/features without overwriting existing model artifacts.
3. Add focused tests before new training runs; keep the current model as a baseline snapshot.
4. Reproduce baseline metrics under the recorded settings and investigate differences.
5. Add comparable final-cycle validation, NASA score, and visual diagnostics.
6. Run controlled feature ablations, then bounded hyperparameter search using validation only.
7. Log and register the selected candidate after its bundle and inference contract pass checks.

## Methodological limitations to retain in reports

- FD001 is one of four simulated sub-datasets and does not demonstrate generalization to multiple operating regimes or real fleets.
- Training trajectories run to failure, whereas test trajectories are truncated and have supplied residual-life labels; their row populations differ.
- NASA score is asymmetric and strongly penalizes late maintenance warnings; RMSE/MAE alone do not represent operational utility.
- A random engine holdout provides a useful development estimate but not a temporal or fleet-level external validation.
- Feature importance is descriptive, not causal. Ablation on the fixed validation protocol is needed to estimate feature-group contribution.
- Simulated drift/retraining demonstrates mechanics, not a validated maintenance policy or proof of improved real-world outcomes.
