"""Pytest suite verifying MLflow 5-fold serving, authentic metrics, rolling buffer, and drift gate."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

from fastapi.testclient import TestClient

from api.main import app
from ml.common.labels import USEFUL_SENSORS, load_fd001
from ml.lstm.evaluate import recompute_bundle_metrics
from ml.lstm.predict import LSTMInferenceBundle, register_bundle_in_mlflow
from monitoring.retrain_pipeline import build_drift_adapted_staging_data, compute_drift_offsets, evaluate_bundle_on_drifted_val
from streaming.windowing import EngineRollingBuffer


def test_authentic_bundle_metrics_no_handwritten_zeros() -> None:
    payload = recompute_bundle_metrics(artifact_dir="artifacts/lstm", data_dir="data")
    assert payload["val"]["rmse"] > 0 and payload["val"]["nasa_score"] > 0
    assert payload["val"]["overestimation_pct"] > 0
    assert abs(payload["test"]["rmse"] - 14.32) < 0.05

    saved = json.loads(Path("artifacts/lstm/metrics.json").read_text(encoding="utf-8"))
    assert saved["val"]["nasa_score"] > 0 and saved["val"]["overestimation_pct"] > 0


def test_rolling_buffer_early_padding_ordering_and_consistent_late_drop() -> None:
    buf = EngineRollingBuffer(window_size=4, ema_warmup=2, min_cycles_to_predict=2)
    # max_keep = 4 + 2 = 6

    def make_msg(cycle: int) -> dict:
        return {
            "engine_id": 1,
            "cycle": cycle,
            "setting_1": 0.0,
            "setting_2": 0.0,
            "setting_3": 100.0,
            "sensors": {s: float(cycle) for s in USEFUL_SENSORS},
            "event_ts": time.time() - 0.1,
        }

    # Cycle 10 alone (< min_cycles_to_predict=2) -> not ready yet
    u1 = buf.add(make_msg(10))
    assert not u1.ready

    # Cycle 11 (2 cycles >= min_cycles_to_predict=2, < window_size=4) -> emits early padded window!
    u2 = buf.add(make_msg(11))
    assert u2.ready and u2.is_padded and [r["cycle"] for r in u2.window] == [10, 11]

    buf.add(make_msg(12))
    u4 = buf.add(make_msg(14))
    assert u4.ready and not u4.is_padded and [r["cycle"] for r in u4.window] == [10, 11, 12, 14]

    # Out-of-order delayed cycle 13 arrives -> reordered cleanly
    u5 = buf.add(make_msg(13))
    assert u5.ready and u5.out_of_order_fixed
    assert [r["cycle"] for r in u5.window] == [10, 11, 12, 13, 14]

    # Cycle 8 is <= (14 - max_keep=6) -> dropped as late!
    u_late = buf.add(make_msg(8))
    assert not u_late.ready and u_late.dropped_late

    # Duplicate cycle 13 -> ignored
    u_dup = buf.add(make_msg(13))
    assert not u_dup.ready and u_dup.is_duplicate


def test_mlflow_full_5fold_registration_and_fastapi_serving(monkeypatch) -> None:
    monkeypatch.setattr("api.main.MODEL_BACKEND", "lstm")
    monkeypatch.setattr("api.main._bundle", None)
    ver = register_bundle_in_mlflow(
        artifact_dir="artifacts/lstm",
        tracking_uri="http://localhost:5000",
        run_name="v6_full_5fold_ensemble_bundle",
        set_production_alias=False,
    )
    assert ver is not None
    monkeypatch.setattr("api.main.MLFLOW_MODEL_URI", f"models:/fd001_rul_lstm/{ver}")

    _, test_df, rul_df = load_fd001("data", rul_cap=125)
    with TestClient(app) as client:
        api_key = os.getenv("FASTAPI_API_KEY", "").strip()
        hdrs = {"X-API-Key": api_key} if api_key else {}
        r_reload = client.post("/reload", headers=hdrs)
        assert r_reload.status_code == 200, r_reload.text

        h = client.get("/health").json()
        assert h["status"] == "ok"
        assert h["n_folds_loaded"] == 5
        assert h["source"].startswith("mlflow:"), f"Expected MLflow source, got {h['source']}"

        # Test early padded prediction (only 8 cycles sent instead of 40) + full 40-cycle prediction
        critical_eid = int(rul_df["RUL"].idxmin()) + 1
        for eid, tail_n in [(1, 8), (critical_eid, 40)]:
            sub = test_df[test_df["engine_id"] == eid].tail(tail_n)
            window = [
                {
                    "cycle": int(row["cycle"]),
                    "setting_1": float(row["setting_1"]),
                    "setting_2": float(row["setting_2"]),
                    "setting_3": float(row["setting_3"]),
                    **{s: float(row[s]) for s in USEFUL_SENSORS},
                }
                for _, row in sub.iterrows()
            ]
            resp = client.post(
                "/predict",
                json={"engine_id": eid, "cycle": int(sub["cycle"].iloc[-1]), "window": window},
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert 0.0 <= body["predicted_rul"] <= 125.0


def test_drift_degrades_unadapted_champion_on_held_out_drifted_val(tmp_path: Path) -> None:
    clean_train, _, _ = load_fd001("data", rul_cap=125)
    offsets = compute_drift_offsets(
        clean_train_df=clean_train,
        live_csv=tmp_path / "nonexistent.csv",
        drift_sensors=["s4", "s7", "s11", "s12", "s15"],
        fallback_sigma=2.5,
    )
    va_drifted = build_drift_adapted_staging_data(Path("data"), tmp_path / "staging", offsets, train_cutoff=80)
    bundle = LSTMInferenceBundle(artifact_dir="artifacts/lstm")
    drifted_metrics = evaluate_bundle_on_drifted_val(bundle, va_drifted)
    # Unadapted champion's Val RMSE (~12.35 clean) genuinely degrades substantially under +2.5 std sensor drift
    assert drifted_metrics["rmse"] > 18.0, f"Expected drift degradation >18 RMSE, got {drifted_metrics['rmse']}"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
