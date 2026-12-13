"""Drift-adapted MLOps retraining pipeline with Drifted-Validation Champion/Challenger Gate."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests

from ml.common.labels import COLS, USEFUL_SENSORS, load_fd001_train
from ml.common.windowing import create_engine_windows
from ml.lstm.evaluate import compute_metrics
from ml.lstm.predict import LSTMInferenceBundle, register_bundle_in_mlflow
from ml.lstm.train import train_lstm

DEFAULT_DRIFT_SENSORS = ["s4", "s7", "s11", "s12", "s15"]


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
            # Check if live data actually exhibits meaningful shift (> 0.5 std on any sensor)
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
    tr_drifted["engine_id"] = tr_drifted["engine_id"] + 100  # distinct IDs 101..180

    va_drifted = raw_train[raw_train["engine_id"] > train_cutoff].copy()
    va_drifted["engine_id"] = va_drifted["engine_id"] + 200  # IDs 281..300 (> 180 cutoff)

    for s, delta in offsets.items():
        if delta != 0.0:
            tr_drifted[s] = tr_drifted[s].astype(float) + delta
            va_drifted[s] = va_drifted[s].astype(float) + delta

    # Keep the final decision engines out of checkpoint selection. Split both
    # versions of each source engine together across the internal boundary.
    inner_ids = tr_clean.engine_id > int(0.8 * train_cutoff)
    internal = tr_drifted.loc[inner_ids].copy()
    internal["engine_id"] += 200
    combined_train = pd.concat([tr_clean.loc[~inner_ids], tr_drifted.loc[~inner_ids], internal], ignore_index=True)
    combined_train.to_csv(staging_data_dir / "train_FD001.txt", sep=" ", header=False, index=False)

    # Uncapped ground truth is available once these simulation trajectories finish.
    max_cyc = va_drifted.groupby("engine_id")["cycle"].transform("max")
    va_drifted["RUL"] = max_cyc - va_drifted["cycle"]
    return va_drifted


def evaluate_bundle_on_drifted_val(bundle: LSTMInferenceBundle, va_drifted: pd.DataFrame) -> dict[str, float]:
    """Evaluate any LSTMInferenceBundle (Champion or Candidate) on identical held-out drifted windows."""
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


def reload_fastapi(api_url: str) -> bool:
    try:
        resp = requests.post(f"{api_url.rstrip('/')}/reload", timeout=15)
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
) -> dict:
    """Adapt model to drifted sensor regime and promote ONLY if it beats Champion on drifted validation."""
    src_data = Path(data_dir)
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

    # 1. Benchmark current production Champion on the drifted validation distribution
    champ_bundle = LSTMInferenceBundle.from_mlflow_or_local(
        mlflow_uri=mlflow_uri,
        fallback_dir=prod_path,
        prefer_mlflow=not no_mlflow,
    )
    champ_drifted_metrics = evaluate_bundle_on_drifted_val(champ_bundle, va_drifted)
    clean_holdout = clean_train[clean_train.engine_id > 80].copy()
    clean_holdout["RUL"] = clean_holdout.RUL_uncapped
    champ_clean = evaluate_bundle_on_drifted_val(champ_bundle, clean_holdout)
    champ_val_rmse = float(champ_drifted_metrics["rmse"])
    print(f"[Retrain] Current Champion RMSE on drifted validation engines: {champ_val_rmse:.2f}")

    # 2. Train drift-adapted Candidate (Engines 1..180 train, Engines 281..300 held-out val)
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
        no_mlflow=True,  # Register only after gate evaluation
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
        and cand_clean["nasa_score"] <= champ_clean["nasa_score"]
        and cand_val_rmse < champ_val_rmse - min_improvement
        and cand_drifted_metrics["nasa_score"] < champ_drifted_metrics["nasa_score"]
    )
    promoted = False
    reloaded = False
    mlflow_ver = None

    if improved or force_promote:
        reason = "improved Drifted-Val RMSE" if improved else "force_promote=True"
        print(
            f"[GATE PASS] Candidate Drifted-Val RMSE ({cand_val_rmse:.2f}) beats Champion ({champ_val_rmse:.2f}) "
            f"({reason}). Promoting full bundle..."
        )
        swap_artifacts_atomically(cand_path, prod_path)
        if not no_mlflow:
            mlflow_ver = register_bundle_in_mlflow(
                artifact_dir=prod_path,
                tracking_uri=mlflow_uri,
                run_name=f"drift_adapted_k{train_args.n_folds}_w40",
                set_production_alias=True,
            )
        reloaded = reload_fastapi(api_url)
        promoted = True
    else:
        print(
            f"[GATE REJECT] Candidate Drifted-Val RMSE ({cand_val_rmse:.2f}) >= Champion ({champ_val_rmse:.2f}). "
            f"Keeping existing production model."
        )
        shutil.rmtree(cand_path, ignore_errors=True)

    return {
        "promoted": promoted,
        "reloaded_api": reloaded,
        "mlflow_production_version": mlflow_ver,
        "champion_drifted_val_rmse": round(champ_val_rmse, 2),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Drift-Adapted MLOps Retraining & Champion/Challenger Gate")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--prod-dir", default="artifacts/lstm")
    p.add_argument("--live-csv", default="data/live_window.csv")
    p.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    p.add_argument("--api-url", default=os.getenv("FASTAPI_URL", "http://localhost:8000"))
    p.add_argument("--fast", action="store_true", help="Fast 1-fold demo retraining (~1 min on CPU)")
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
    )
    print(json.dumps(summary, indent=2))
