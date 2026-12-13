"""A5 verification: single @production champion in MLflow served by FastAPI + side-by-side comparison in one experiment."""

from __future__ import annotations

import os

import pytest
import requests

os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
os.environ.setdefault("no_proxy", "localhost,127.0.0.1")

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


def test_a5_single_production_champion_and_fastapi_health() -> None:
    sess = requests.Session()
    sess.trust_env = False
    try:
        r = sess.get(f"{FASTAPI_URL}/health", timeout=5)
    except Exception as exc:
        pytest.skip(f"FastAPI not reachable ({exc})")
    assert r.status_code == 200, r.text
    h = r.json()
    assert h["status"] == "ok"
    assert h["source"].startswith("mlflow:"), f"Expected MLflow source, got {h}"
    assert h["registered_model"] == "fd001_rul_champion"
    assert h["alias"] == "production"
    assert h["version"] is not None
    assert h["model_type"] == "xgboost"
    assert int(h["rul_cap"]) == 130

    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient(tracking_uri=MLFLOW_URI)

    # Exactly one @production alias across all registered models
    prod_holders = [
        rm.name
        for rm in client.search_registered_models()
        if "production" in (getattr(rm, "aliases", {}) or {})
    ]
    assert prod_holders == ["fd001_rul_champion"], f"Expected only fd001_rul_champion@production, got {prod_holders}"

    # Both XGBoost and LSTM appear side by side in D1-FD001-RUL with matching metric keys
    exp = client.get_experiment_by_name("D1-FD001-RUL")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=200)
    families = {run.data.params.get("model_family") for run in runs if "test_rmse" in run.data.metrics}
    assert {"xgboost", "lstm"}.issubset(families), f"Expected both xgboost and lstm in D1-FD001-RUL, got {families}"
