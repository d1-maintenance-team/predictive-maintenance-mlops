"""Verification tests for Student A modules: Rolling Buffer, FastAPI, and MLflow alias."""

from __future__ import annotations

import time
from fastapi.testclient import TestClient

from api.main import app
from ml.common.labels import USEFUL_SENSORS, load_fd001
from monitoring.retrain_pipeline import promote_mlflow_alias
from streaming.windowing import EngineRollingBuffer


def test_rolling_buffer_ordering_duplicates_and_late_drop() -> None:
    buf = EngineRollingBuffer(window_size=3, ema_warmup=0)

    def make_msg(cycle: int) -> dict:
        return {
            "engine_id": 1,
            "cycle": cycle,
            "setting_1": 0.0,
            "setting_2": 0.0,
            "setting_3": 100.0,
            "sensors": {s: float(cycle) for s in USEFUL_SENSORS},
            "event_ts": time.time() - 0.25,
        }

    u1 = buf.add(make_msg(10))
    assert not u1.ready

    u2 = buf.add(make_msg(11))
    assert not u2.ready

    # Early cycle 13 arrives before 12 -> emits [10, 11, 13]
    u3 = buf.add(make_msg(13))
    assert u3.ready and [r["cycle"] for r in u3.window] == [10, 11, 13]

    # Out-of-order delayed cycle 12 arrives -> reordered cleanly to [11, 12, 13]
    u4 = buf.add(make_msg(12))
    assert u4.ready and u4.out_of_order_fixed
    assert [r["cycle"] for r in u4.window] == [11, 12, 13]

    # Severely late cycle 9 (9 <= 13 - 3 = 10) -> dropped!
    u5 = buf.add(make_msg(9))
    assert not u5.ready and u5.dropped_late

    # Duplicate cycle 12 -> ignored!
    u6 = buf.add(make_msg(12))
    assert not u6.ready and u6.is_duplicate

    assert buf.stats["late_dropped"] == 1
    assert buf.stats["duplicates_ignored"] == 1
    assert buf.stats["out_of_order_fixed"] == 1
    print("[PASS] EngineRollingBuffer: ordering, deduplication, and late-event drop verified.")


def test_fastapi_endpoints_on_real_fd001() -> None:
    _, test_df, rul_df = load_fd001("data", rul_cap=125)

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200, r_health.text
        h = r_health.json()
        assert h["status"] == "ok" and h["n_folds_loaded"] == 5 and h["window_size"] == 40
        print(f"[PASS] GET /health -> {h}")

        # Test a healthy engine (Engine 1, True RUL = 112) and a critical engine (lowest true RUL)
        critical_eid = int(rul_df["RUL"].idxmin()) + 1
        for eid in [1, critical_eid]:
            sub = test_df[test_df["engine_id"] == eid].tail(40)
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
            true_rul = float(rul_df.iloc[eid - 1, 0])
            print(
                f"[PASS] POST /predict Engine {eid:03d} -> pred={body['predicted_rul']} "
                f"({body['status']}) | true={true_rul} | latency={body['latency_ms']}ms"
            )

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200 and r_metrics.json()["predictions_total"] == 2
        print(f"[PASS] GET /metrics -> {r_metrics.json()}")

        r_reload = client.post("/reload")
        assert r_reload.status_code == 200 and r_reload.json()["reloaded"] is True
        print(f"[PASS] POST /reload -> {r_reload.json()}")


def test_set_mlflow_production_alias() -> None:
    ver = promote_mlflow_alias("http://localhost:5000", model_name="fd001_rul_lstm", alias="production")
    assert ver is not None
    print(f"[PASS] MLflow @production alias verified -> version {ver}")


if __name__ == "__main__":
    test_rolling_buffer_ordering_duplicates_and_late_drop()
    test_fastapi_endpoints_on_real_fd001()
    test_set_mlflow_production_alias()
    print("\nALL STUDENT A UNIT & API TESTS PASSED!")
