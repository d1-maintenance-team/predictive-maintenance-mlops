"""Automated MLOps retraining pipeline with Champion/Challenger validation gate & MLflow promotion."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import requests

from ml.lstm.train import train_lstm


def load_champion_metrics(prod_dir: Path) -> dict | None:
    metrics_file = prod_dir / "metrics.json"
    if not metrics_file.exists():
        return None
    return json.loads(metrics_file.read_text(encoding="utf-8"))


def promote_mlflow_alias(tracking_uri: str, model_name: str = "fd001_rul_lstm", alias: str = "production") -> str | None:
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient()
        versions = client.search_model_versions(f"name='{model_name}'")
        if not versions:
            return None
        latest_ver = max(versions, key=lambda v: int(v.version)).version
        client.set_registered_model_alias(model_name, alias, str(latest_ver))
        print(f"[MLflow] Set @{alias} -> {model_name} version {latest_ver}")
        return str(latest_ver)
    except Exception as exc:
        print(f"[MLflow] Alias update skipped ({exc})")
        return None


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
    mlflow_uri: str = "http://localhost:5000",
    api_url: str = "http://localhost:8000",
    fast_demo: bool = False,
    min_improvement: float = 0.0,
    force_promote: bool = False,
    no_mlflow: bool = False,
) -> dict:
    """Train a candidate model in staging, validate against current champion, promote only if better."""
    prod_path = Path(prod_dir)
    cand_path = prod_path.parent / "lstm_candidate"
    if cand_path.exists():
        shutil.rmtree(cand_path)

    champion = load_champion_metrics(prod_path)
    champ_val_rmse = float(champion["val"]["rmse"]) if champion else float("inf")
    print(f"[Retrain] Current champion Val RMSE: {champ_val_rmse:.2f}")

    train_args = SimpleNamespace(
        data_dir=data_dir,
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
        batch_size=64,
        epochs=15 if fast_demo else 40,
        patience=5 if fast_demo else 10,
        lr=5e-4,
        weight_decay=5e-4,
        seed=int(time.time()) % 10000,
        mlflow_uri=mlflow_uri,
        no_mlflow=no_mlflow,
    )

    metrics = train_lstm(train_args)
    cand_val_rmse = float(metrics["val"]["rmse"])
    cand_test_rmse = float(metrics["test"]["rmse"])

    improved = cand_val_rmse < (champ_val_rmse - min_improvement)
    promoted = False
    reloaded = False
    mlflow_ver = None

    if improved or force_promote:
        reason = "improved Val RMSE" if improved else "force_promote=True"
        print(
            f"[GATE PASS] Candidate Val RMSE ({cand_val_rmse:.2f}) beats Champion ({champ_val_rmse:.2f}) "
            f"or override ({reason}). Promoting..."
        )
        swap_artifacts_atomically(cand_path, prod_path)
        if not no_mlflow:
            mlflow_ver = promote_mlflow_alias(mlflow_uri)
        reloaded = reload_fastapi(api_url)
        promoted = True
    else:
        print(
            f"[GATE REJECT] Candidate Val RMSE ({cand_val_rmse:.2f}) did NOT beat Champion ({champ_val_rmse:.2f}). "
            f"Keeping existing production model."
        )
        shutil.rmtree(cand_path, ignore_errors=True)

    return {
        "promoted": promoted,
        "reloaded_api": reloaded,
        "mlflow_production_version": mlflow_ver,
        "champion_val_rmse": champ_val_rmse,
        "candidate_val_rmse": cand_val_rmse,
        "candidate_test_rmse": cand_test_rmse,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Automated MLOps Retraining & Champion/Challenger Gate")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--prod-dir", default="artifacts/lstm")
    p.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    p.add_argument("--api-url", default=os.getenv("FASTAPI_URL", "http://localhost:8000"))
    p.add_argument("--fast", action="store_true", help="Fast 1-fold demo retraining (~1 min on CPU)")
    p.add_argument("--min-improvement", type=float, default=0.0, help="Required Val RMSE drop to promote")
    p.add_argument("--force-promote", action="store_true", help="Force promotion even if Val RMSE is higher")
    p.add_argument("--no-mlflow", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    summary = run_retraining_pipeline(
        data_dir=cli_args.data_dir,
        prod_dir=cli_args.prod_dir,
        mlflow_uri=cli_args.mlflow_uri,
        api_url=cli_args.api_url,
        fast_demo=cli_args.fast,
        min_improvement=cli_args.min_improvement,
        force_promote=cli_args.force_promote,
        no_mlflow=cli_args.no_mlflow,
    )
    print(json.dumps(summary, indent=2))
