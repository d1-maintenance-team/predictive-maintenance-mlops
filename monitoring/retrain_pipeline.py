"""Family-aware drift-adapted retraining pipeline with dual (drifted + clean) Champion/Challenger Gate."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import requests

from ml.common.cmapss import add_rul_labels
from ml.common.labels import COLS, USEFUL_SENSORS, load_fd001_train
from ml.common.windowing import create_engine_windows
from ml.lstm.evaluate import compute_metrics
from ml.lstm.predict import LSTMInferenceBundle, register_bundle_in_mlflow
from ml.lstm.train import train_lstm

DEFAULT_DRIFT_SENSORS = ["s4", "s7", "s11", "s12", "s15"]
CHAMPION_MODEL_NAME = "fd001_rul_champion"
EXPERIMENT_NAME = "D1-FD001-RUL"


def compute_drift_offsets(
    clean_train_df: pd.DataFrame,
    live_csv: Path,
    drift_sensors: list[str],
    fallback_sigma: float = 2.5,
) -> dict[str, float]:
    """Estimate per-sensor shift from live_window.csv vs training baseline, or use synthetic sigma shift."""
    clean_means = clean_train_df[USEFUL_SENSORS].mean()
    clean_stds = clean_train_df[USEFUL_SENSORS].std().replace(0.0, 1.0)

    if live_csv.exists():
        live_df = pd.read_csv(live_csv)
        valid_cols = [s for s in USEFUL_SENSORS if s in live_df.columns]
        if len(live_df) >= 20 and len(valid_cols) == len(USEFUL_SENSORS):
            live_means = live_df[USEFUL_SENSORS].mean()
            diffs = (live_means - clean_means).to_dict()
            max_z = max(abs(diffs[s]) / float(clean_stds[s]) for s in USEFUL_SENSORS)
            if max_z >= 0.5:
                print(f"[Retrain] Estimated live sensor drift from {live_csv} (max z-shift={max_z:.2f} sigma)")
                return {s: float(diffs[s]) for s in USEFUL_SENSORS}

    print(f"[Retrain] Applying synthetic drift (+{fallback_sigma} std on {drift_sensors})")
    return {
        s: (float(fallback_sigma * clean_stds[s]) if s in drift_sensors else 0.0)
        for s in USEFUL_SENSORS
    }


def build_drift_adapted_staging_data(
    src_data_dir: Path,
    staging_data_dir: Path,
    offsets: dict[str, float],
    train_cutoff: int = 80,
) -> pd.DataFrame:
    """Reserve original engines above the cutoff for the final promotion gate."""
    if staging_data_dir.exists():
        shutil.rmtree(staging_data_dir)
    staging_data_dir.mkdir(parents=True, exist_ok=True)

    raw_train = pd.read_csv(src_data_dir / "train_FD001.txt", sep=r"\s+", header=None, names=COLS)

    tr_clean = raw_train[raw_train["engine_id"] <= train_cutoff].copy()
    tr_drifted = tr_clean.copy()
    tr_drifted["engine_id"] = tr_drifted["engine_id"] + 100

    va_drifted = raw_train[raw_train["engine_id"] > train_cutoff].copy()
    va_drifted["engine_id"] = va_drifted["engine_id"] + 200

    for s, delta in offsets.items():
        if delta != 0.0:
            tr_drifted[s] = tr_drifted[s].astype(float) + delta
            va_drifted[s] = va_drifted[s].astype(float) + delta

    inner_ids = tr_clean.engine_id > int(0.8 * train_cutoff)
    internal = tr_drifted.loc[inner_ids].copy()
    internal["engine_id"] += 200
    combined_train = pd.concat([tr_clean.loc[~inner_ids], tr_drifted.loc[~inner_ids], internal], ignore_index=True)
    combined_train.to_csv(staging_data_dir / "train_FD001.txt", sep=" ", header=False, index=False)

    max_cyc = va_drifted.groupby("engine_id")["cycle"].transform("max")
    va_drifted["RUL"] = max_cyc - va_drifted["cycle"]
    return va_drifted


def evaluate_bundle_on_drifted_val(bundle: LSTMInferenceBundle, va_drifted: pd.DataFrame) -> dict[str, float]:
    """Evaluate any LSTMInferenceBundle on identical held-out windows."""
    w = int(bundle.config.get("window_size", 40))
    rul_cap = float(bundle.config.get("rul_cap", 125))
    feat_cols = bundle.config.get("feature_cols", USEFUL_SENSORS)

    fold_preds = []
    y_true = None
    for model, norm in zip(bundle.models, bundle.normalizers):
        va_norm = norm.transform(va_drifted, sensors=USEFUL_SENSORS)
        X_va, y_va = create_engine_windows(va_norm, window_size=w, sensors=feat_cols)
        if y_true is None:
            y_true = y_va
        import torch

        preds = []
        with torch.no_grad():
            for i in range(0, len(X_va), 256):
                xb = torch.tensor(X_va[i : i + 256], dtype=torch.float32, device=bundle.device)
                preds.append(model(xb).cpu().numpy())
        fold_preds.append(np.concatenate(preds, axis=0))

    ens_pred = np.clip(np.mean(fold_preds, axis=0), 0.0, rul_cap)
    return compute_metrics(y_true, ens_pred)


def _get_production_family(mlflow_uri: str, model_name: str = CHAMPION_MODEL_NAME, alias: str = "production") -> str:
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(mlflow_uri)
        client = MlflowClient(tracking_uri=mlflow_uri)
        mv = client.get_model_version_by_alias(model_name, alias)
        fam = (mv.tags or {}).get("model_family") or (mv.tags or {}).get("model_type")
        if fam:
            return str(fam).lower()
    except Exception as exc:
        print(f"[Retrain] Could not read @{alias} tag from MLflow ({exc}); defaulting to xgboost")
    return "xgboost"


def _to_xgb_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={"setting_1": "setting1", "setting_2": "setting2", "setting_3": "setting3"}).copy()
    return out


def _evaluate_xgb_bundle(bundle, df: pd.DataFrame) -> dict[str, float]:
    from ml.xgboost.features import feature_matrix, make_features
    from ml.xgboost.predict import RAW_COLUMNS

    xgb_df = _to_xgb_frame(df)
    y_true = xgb_df["RUL"].to_numpy(dtype=np.float64)
    preds_all = []
    for model, prep in zip(bundle.models, bundle.preprocessors):
        prepped = prep.transform(xgb_df.loc[:, RAW_COLUMNS])
        engineered = make_features(prepped, feature_config=bundle.feature_config)
        X = feature_matrix(engineered, feature_config=bundle.feature_config)
        preds_all.append(model.predict(X))
    ens = np.clip(np.mean(preds_all, axis=0), 0.0, float(bundle.config["rul_cap"]))
    return compute_metrics(y_true, ens)


def _train_xgb_candidate(
    train_df: pd.DataFrame,
    cand_dir: Path,
    *,
    rul_cap: int = 130,
    fast_demo: bool = True,
) -> Path:
    from xgboost import XGBRegressor
    from ml.xgboost.features import FEATURE_CONFIGS, feature_matrix, make_features
    from ml.xgboost.preprocessing import XGBoostPreprocessor

    if cand_dir.exists():
        shutil.rmtree(cand_dir)
    cand_dir.mkdir(parents=True, exist_ok=True)

    feature_config = "multiscale_ema_degradation"
    prep_mode = "regime_ema15"
    xgb_df = add_rul_labels(_to_xgb_frame(train_df), cap=rul_cap)

    # Split internal train/early-stop by engine_id
    eids = sorted(xgb_df["engine_id"].unique())
    split_idx = max(1, int(0.85 * len(eids)))
    tr_ids = set(eids[:split_idx])
    tr_raw = xgb_df[xgb_df["engine_id"].isin(tr_ids)].copy()
    es_raw = xgb_df[~xgb_df["engine_id"].isin(tr_ids)].copy()

    prep = XGBoostPreprocessor(mode=prep_mode)
    tr_prepped = prep.fit_transform(tr_raw)
    es_prepped = prep.transform(es_raw)

    tr_feat = make_features(tr_prepped, feature_config=feature_config)
    es_feat = make_features(es_prepped, feature_config=feature_config)
    X_tr = feature_matrix(tr_feat, feature_config=feature_config)
    y_tr = tr_raw["RUL"].clip(upper=rul_cap).to_numpy(dtype=np.float32)
    X_es = feature_matrix(es_feat, feature_config=feature_config)
    y_es = es_raw["RUL"].clip(upper=rul_cap).to_numpy(dtype=np.float32)

    params = {
        "n_estimators": 400 if fast_demo else 1500,
        "max_depth": 4,
        "learning_rate": 0.05 if fast_demo else 0.02,
        "min_child_weight": 10,
        "subsample": 0.75,
        "colsample_bytree": 0.45,
        "reg_alpha": 1.5,
        "reg_lambda": 8.0,
        "gamma": 0.2,
        "early_stopping_rounds": 40,
    }
    model = XGBRegressor(**params, random_state=42, n_jobs=2, objective="reg:squarederror", eval_metric="rmse")
    model.fit(X_tr, y_tr, eval_set=[(X_es, y_es)], verbose=False)

    model.save_model(str(cand_dir / "fold_0.json"))
    joblib.dump(prep, cand_dir / "fold_0_normalizer.joblib")
    feature_cols = list(FEATURE_CONFIGS[feature_config])
    meta = {
        "model_version": f"2.1.0-drift-adapted-{int(time.time())}",
        "rul_cap": rul_cap,
        "feature_config": feature_config,
        "preprocessing_mode": prep_mode,
        "feature_columns": feature_cols,
        "cv_folds": 1,
    }
    joblib.dump(meta, cand_dir / "xgboost_metadata.joblib")
    (cand_dir / "model_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return cand_dir


def reload_fastapi(api_url: str) -> bool:
    try:
        headers = {}
        key = os.getenv("FASTAPI_API_KEY", "").strip()
        if key:
            headers["X-API-Key"] = key
        resp = requests.post(f"{api_url.rstrip('/')}/reload", headers=headers, timeout=15)
        resp.raise_for_status()
        print(f"[FastAPI] Hot-reloaded production model: {resp.json()}")
        return True
    except Exception as exc:
        print(f"[FastAPI] Reload skipped (server offline or unreachable: {exc})")
        return False


def swap_artifacts_atomically(candidate_dir: Path, prod_dir: Path) -> None:
    backup_dir = prod_dir.parent / f"{prod_dir.name}_backup_{int(time.time())}"
    if prod_dir.exists():
        shutil.copytree(prod_dir, backup_dir)
        shutil.rmtree(prod_dir)
    shutil.copytree(candidate_dir, prod_dir)
    shutil.rmtree(candidate_dir)
    print(f"[Promote] Swapped {candidate_dir} -> {prod_dir} (previous backup: {backup_dir.name})")


def _run_xgboost_retraining(
    *,
    src_data: Path,
    live_csv: Path,
    mlflow_uri: str,
    api_url: str,
    fast_demo: bool,
    drift_sigma: float,
    drift_sensors: list[str],
    min_improvement: float,
    force_promote: bool,
    no_mlflow: bool,
) -> dict:
    from ml.xgboost.predict import XGBoostInferenceBundle

    raw_train = pd.read_csv(src_data / "train_FD001.txt", sep=r"\s+", header=None, names=COLS)
    clean_train = load_fd001_train(str(src_data), rul_cap=130)
    offsets = compute_drift_offsets(
        clean_train_df=clean_train[clean_train.engine_id <= 80],
        live_csv=live_csv,
        drift_sensors=drift_sensors,
        fallback_sigma=drift_sigma,
    )

    # Split 1..80 train (clean + drifted) and 81..100 held-out validation (both clean and drifted)
    tr_clean = raw_train[raw_train["engine_id"] <= 80].copy()
    tr_drifted = tr_clean.copy()
    tr_drifted["engine_id"] = tr_drifted["engine_id"] + 100
    va_clean = raw_train[raw_train["engine_id"] > 80].copy()
    va_drifted = va_clean.copy()
    va_drifted["engine_id"] = va_drifted["engine_id"] + 200

    for s, delta in offsets.items():
        if delta != 0.0:
            tr_drifted[s] = tr_drifted[s].astype(float) + delta
            va_drifted[s] = va_drifted[s].astype(float) + delta

    for frame in (va_clean, va_drifted):
        max_cyc = frame.groupby("engine_id")["cycle"].transform("max")
        frame["RUL"] = max_cyc - frame["cycle"]

    # Load current champion (prefer MLflow @production)
    champ_bundle = None
    if not no_mlflow:
        try:
            import mlflow

            mlflow.set_tracking_uri(mlflow_uri)
            dl_root = Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{CHAMPION_MODEL_NAME}@production"))
            manifests = list(dl_root.rglob("model_manifest.json"))
            if manifests:
                champ_bundle = XGBoostInferenceBundle(model_path=manifests[0].parent)
        except Exception as exc:
            print(f"[Retrain] MLflow champion download failed ({exc}); using local XGBoost bundle")
    if champ_bundle is None:
        champ_bundle = XGBoostInferenceBundle(model_path=Path("models/xgboost/final_ensemble"))

    champ_drifted = _evaluate_xgb_bundle(champ_bundle, va_drifted)
    champ_clean = _evaluate_xgb_bundle(champ_bundle, va_clean)

    cand_dir = Path("artifacts/xgb_candidate")
    combined = pd.concat([tr_clean, tr_drifted], ignore_index=True)
    _train_xgb_candidate(combined, cand_dir, rul_cap=int(champ_bundle.config.get("rul_cap", 130)), fast_demo=fast_demo)
    cand_bundle = XGBoostInferenceBundle(model_path=cand_dir)
    cand_drifted = _evaluate_xgb_bundle(cand_bundle, va_drifted)
    cand_clean = _evaluate_xgb_bundle(cand_bundle, va_clean)

    # Dual gate: candidate must beat champion on BOTH drifted AND clean held-out validation engines
    improved = (
        cand_drifted["rmse"] < champ_drifted["rmse"] - min_improvement
        and cand_clean["rmse"] <= champ_clean["rmse"]
    )
    promoted = False
    reloaded = False
    mlflow_ver = None
    run_id = None

    if not no_mlflow:
        import mlflow
        import mlflow.pyfunc
        from mlflow.tracking import MlflowClient

        class _XGBRetrainPyFunc(mlflow.pyfunc.PythonModel):
            def load_context(self, context):
                from ml.xgboost.predict import XGBoostInferenceBundle as _B
                self.bundle = _B(context.artifacts["model_bundle"])

            def predict(self, context, model_input):
                if "engine_id" in model_input.columns:
                    return [self.bundle.predict_from_dataframe(g) for _, g in model_input.groupby("engine_id", sort=True)]
                return [self.bundle.predict_from_dataframe(model_input)]

        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment(EXPERIMENT_NAME)
        with mlflow.start_run(run_name="drift_retrain_xgboost_candidate") as run:
            run_id = run.info.run_id
            mlflow.log_params({
                "model_family": "xgboost",
                "trigger": "evidently_drift",
                "fast_demo": fast_demo,
                "gate_passed": improved,
                "promoted": bool(improved or force_promote),
            })
            mlflow.log_metrics({
                "champion_drifted_val_rmse": float(champ_drifted["rmse"]),
                "candidate_drifted_val_rmse": float(cand_drifted["rmse"]),
                "champion_clean_val_rmse": float(champ_clean["rmse"]),
                "candidate_clean_val_rmse": float(cand_clean["rmse"]),
            })
            if improved or force_promote:
                info = mlflow.pyfunc.log_model(
                    name="model",
                    python_model=_XGBRetrainPyFunc(),
                    artifacts={"model_bundle": str(cand_dir)},
                    registered_model_name=CHAMPION_MODEL_NAME,
                )
                client = MlflowClient(tracking_uri=mlflow_uri)
                matches = [v for v in client.search_model_versions(f"name='{CHAMPION_MODEL_NAME}'") if v.run_id == info.run_id]
                if matches:
                    mlflow_ver = str(matches[0].version)
                    client.set_model_version_tag(CHAMPION_MODEL_NAME, mlflow_ver, "model_family", "xgboost")
                    client.set_model_version_tag(CHAMPION_MODEL_NAME, mlflow_ver, "model_type", "xgboost")
                    client.set_model_version_tag(CHAMPION_MODEL_NAME, mlflow_ver, "rul_cap", str(cand_bundle.config["rul_cap"]))
                    client.set_registered_model_alias(CHAMPION_MODEL_NAME, "production", mlflow_ver)
                promoted = True

    if promoted:
        reloaded = reload_fastapi(api_url)
    else:
        print(
            f"[GATE REJECT] XGBoost candidate drifted_rmse={cand_drifted['rmse']:.2f} (champ={champ_drifted['rmse']:.2f}), "
            f"clean_rmse={cand_clean['rmse']:.2f} (champ={champ_clean['rmse']:.2f}). Alias unchanged."
        )
    shutil.rmtree(cand_dir, ignore_errors=True)

    return {
        "model_family": "xgboost",
        "gate_passed": improved,
        "promoted": promoted,
        "reloaded_api": reloaded,
        "mlflow_run_id": run_id,
        "mlflow_production_version": mlflow_ver,
        "champion_drifted_val_rmse": round(float(champ_drifted["rmse"]), 3),
        "candidate_drifted_val_rmse": round(float(cand_drifted["rmse"]), 3),
        "champion_clean_val_rmse": round(float(champ_clean["rmse"]), 3),
        "candidate_clean_val_rmse": round(float(cand_clean["rmse"]), 3),
    }


def run_retraining_pipeline(
    data_dir: str = "data",
    prod_dir: str = "artifacts/lstm",
    live_csv: str = "data/live_window.csv",
    mlflow_uri: str = "http://localhost:5000",
    api_url: str = "http://localhost:8000",
    fast_demo: bool = False,
    drift_sigma: float = 2.5,
    drift_sensors: list[str] | None = None,
    min_improvement: float = 0.0,
    force_promote: bool = False,
    no_mlflow: bool = False,
    model_family: str | None = None,
) -> dict:
    """Retrain the model family currently at @production and promote ONLY if it beats Champion on both drifted and clean val."""
    family = (model_family or (_get_production_family(mlflow_uri) if not no_mlflow else "lstm")).lower()
    src_data = Path(data_dir)
    if family == "xgboost":
        return _run_xgboost_retraining(
            src_data=src_data,
            live_csv=Path(live_csv),
            mlflow_uri=mlflow_uri,
            api_url=api_url,
            fast_demo=fast_demo,
            drift_sigma=drift_sigma,
            drift_sensors=drift_sensors or DEFAULT_DRIFT_SENSORS,
            min_improvement=min_improvement,
            force_promote=force_promote,
            no_mlflow=no_mlflow,
        )

    # LSTM path (when @production is an LSTM)
    prod_path = Path(prod_dir)
    cand_path = prod_path.parent / "lstm_candidate"
    staging_data = src_data / "_retrain_drifted_staging"

    clean_train = load_fd001_train(str(src_data), rul_cap=125)
    offsets = compute_drift_offsets(
        clean_train_df=clean_train[clean_train.engine_id <= 80],
        live_csv=Path(live_csv),
        drift_sensors=drift_sensors or DEFAULT_DRIFT_SENSORS,
        fallback_sigma=drift_sigma,
    )
    va_drifted = build_drift_adapted_staging_data(src_data, staging_data, offsets, train_cutoff=80)

    champ_bundle = LSTMInferenceBundle.from_mlflow_or_local(
        mlflow_uri=mlflow_uri,
        model_uri=f"models:/{CHAMPION_MODEL_NAME}@production",
        fallback_dir=prod_path,
        prefer_mlflow=not no_mlflow,
    )
    champ_drifted_metrics = evaluate_bundle_on_drifted_val(champ_bundle, va_drifted)
    clean_holdout = clean_train[clean_train.engine_id > 80].copy()
    clean_holdout["RUL"] = clean_holdout.RUL_uncapped
    champ_clean = evaluate_bundle_on_drifted_val(champ_bundle, clean_holdout)
    champ_val_rmse = float(champ_drifted_metrics["rmse"])

    train_args = SimpleNamespace(
        data_dir=str(staging_data),
        artifact_dir=str(cand_path),
        window_size=40,
        rul_cap=125,
        scaler="minmax",
        ema_span=0,
        dual_ema="3,10,25",
        over_weight=1.25,
        hidden_size=64,
        num_layers=1,
        dropout=0.2,
        bidirectional=True,
        use_conv=True,
        n_folds=1 if fast_demo else 5,
        train_cutoff=180,
        batch_size=64,
        epochs=15 if fast_demo else 30,
        patience=5 if fast_demo else 8,
        lr=5e-4,
        weight_decay=5e-4,
        seed=42,
        mlflow_uri=mlflow_uri,
        no_mlflow=True,
    )

    try:
        train_lstm(train_args)
        cand_bundle = LSTMInferenceBundle(artifact_dir=cand_path)
        cand_drifted_metrics = evaluate_bundle_on_drifted_val(cand_bundle, va_drifted)
        cand_clean = evaluate_bundle_on_drifted_val(cand_bundle, clean_holdout)
        cand_val_rmse = float(cand_drifted_metrics["rmse"])
    finally:
        shutil.rmtree(staging_data, ignore_errors=True)

    improved = (
        cand_clean["rmse"] <= champ_clean["rmse"]
        and cand_val_rmse < champ_val_rmse - min_improvement
    )
    promoted = False
    reloaded = False
    mlflow_ver = None

    if improved or force_promote:
        swap_artifacts_atomically(cand_path, prod_path)
        if not no_mlflow:
            mlflow_ver = register_bundle_in_mlflow(
                artifact_dir=prod_path,
                tracking_uri=mlflow_uri,
                model_name=CHAMPION_MODEL_NAME,
                run_name=f"drift_retrain_lstm_k{train_args.n_folds}_w40",
                set_production_alias=True,
            )
        reloaded = reload_fastapi(api_url)
        promoted = True
    else:
        if not no_mlflow:
            import mlflow

            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment(EXPERIMENT_NAME)
            with mlflow.start_run(run_name="drift_retrain_lstm_candidate_rejected"):
                mlflow.log_params({"model_family": "lstm", "gate_passed": False, "promoted": False})
                mlflow.log_metrics({
                    "champion_drifted_val_rmse": champ_val_rmse,
                    "candidate_drifted_val_rmse": cand_val_rmse,
                    "champion_clean_val_rmse": float(champ_clean["rmse"]),
                    "candidate_clean_val_rmse": float(cand_clean["rmse"]),
                })
        shutil.rmtree(cand_path, ignore_errors=True)

    return {
        "model_family": "lstm",
        "gate_passed": improved,
        "promoted": promoted,
        "reloaded_api": reloaded,
        "mlflow_production_version": mlflow_ver,
        "champion_drifted_val_rmse": round(champ_val_rmse, 3),
        "candidate_drifted_val_rmse": round(cand_val_rmse, 3),
        "champion_clean_val_rmse": round(float(champ_clean["rmse"]), 3),
        "candidate_clean_val_rmse": round(float(cand_clean["rmse"]), 3),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Family-aware Drift-Adapted Retraining & Dual Validation Gate")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--prod-dir", default="artifacts/lstm")
    p.add_argument("--live-csv", default="data/live_window.csv")
    p.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    p.add_argument("--api-url", default=os.getenv("FASTAPI_URL", "http://localhost:8000"))
    p.add_argument("--model-family", choices=["xgboost", "lstm"], default=None)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--drift-sigma", type=float, default=2.5)
    p.add_argument("--min-improvement", type=float, default=0.0)
    p.add_argument("--force-promote", action="store_true")
    p.add_argument("--no-mlflow", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    summary = run_retraining_pipeline(
        data_dir=cli.data_dir,
        prod_dir=cli.prod_dir,
        live_csv=cli.live_csv,
        mlflow_uri=cli.mlflow_uri,
        api_url=cli.api_url,
        fast_demo=cli.fast,
        drift_sigma=cli.drift_sigma,
        min_improvement=cli.min_improvement,
        force_promote=cli.force_promote,
        no_mlflow=cli.no_mlflow,
        model_family=cli.model_family,
    )
    print(json.dumps(summary, indent=2))
