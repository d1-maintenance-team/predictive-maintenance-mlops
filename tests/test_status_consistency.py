"""Unit & cross-system status consistency tests (§15.1)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import requests
from influxdb_client import InfluxDBClient

from ml.common.health import classify, load_thresholds

ROOT = Path(__file__).resolve().parents[1]


def _load_env() -> dict[str, str]:
    env = dict(os.environ)
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env.setdefault(k.strip(), v.strip())
    return env


@pytest.mark.parametrize(
    "pred,low,exp_status,exp_code,exp_flag",
    [
        (19.99, None, "CRITICAL", 2, ""),
        (19.99, 17.0, "CRITICAL", 2, ""),
        (20.0, None, "WARNING", 1, ""),
        (20.0, 19.5, "WARNING", 1, "à surveiller (incertitude)"),
        (21.97, 19.75, "WARNING", 1, "à surveiller (incertitude)"),
        (49.99, None, "WARNING", 1, ""),
        (49.99, 45.0, "WARNING", 1, ""),
        (50.0, None, "NORMAL", 0, ""),
        (50.0, 48.0, "NORMAL", 0, "à surveiller (incertitude)"),
        (55.0, 49.0, "NORMAL", 0, "à surveiller (incertitude)"),
        (80.0, 72.0, "NORMAL", 0, ""),
    ],
)
def test_classify_boundaries_and_uncertainty_flag(
    pred: float, low: float | None, exp_status: str, exp_code: int, exp_flag: str
) -> None:
    d = classify(pred, low, critical=20.0, warning=50.0)
    assert d.status == exp_status
    assert d.status_code == exp_code
    assert d.uncertainty_flag == exp_flag


def test_cross_system_status_consistency_live() -> None:
    """Assert /api/fleet, InfluxDB status tags, Grafana q_crit, and firing alerts all agree."""
    env = _load_env()
    thresholds = load_thresholds()
    crit = float(thresholds["critical"])
    warn = float(thresholds["warning"])

    # 1. FastAPI /api/fleet
    resp = requests.get("http://127.0.0.1:8000/api/fleet?dataset=test", timeout=15)
    assert resp.status_code == 200
    fleet = resp.json()["engines"]
    assert len(fleet) == 100, f"Expected 100 engines in /api/fleet, got {len(fleet)}"

    fleet_status = {int(e["engine_id"]): e["status"] for e in fleet}
    for e in fleet:
        expected = classify(float(e["predicted_rul"]), e.get("rul_low"), critical=crit, warning=warn)
        assert e["status"] == expected.status, f"Engine {e['engine_id']}: {e['status']} != {expected.status}"

    fleet_crit_ids = {eid for eid, st in fleet_status.items() if st == "CRITICAL"}

    # 2. InfluxDB stored status tag + Grafana q_crit query
    bkt = env.get("INFLUX_BUCKET", "engine-metrics")
    org = env.get("INFLUX_ORG", "tdia2")
    tok = env.get("INFLUX_TOKEN", "")
    with InfluxDBClient(url="http://127.0.0.1:8086", token=tok, org=org, timeout=30_000) as c:
        qapi = c.query_api()
        q_tags = (
            f'from(bucket: "{bkt}") |> range(start: 0) '
            f'|> filter(fn: (r) => r._measurement == "engine_health" and r.dataset == "test" and r._field == "predicted_rul") '
            f'|> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last()'
        )
        influx_status: dict[int, str] = {}
        for tbl in qapi.query(q_tags):
            for rec in tbl.records:
                eid = int(rec.values["engine_id"])
                influx_status[eid] = str(rec.values["status"])
        assert influx_status == fleet_status, "InfluxDB stored status tags disagree with /api/fleet"

        q_crit = (
            f'from(bucket: "{bkt}") |> range(start: 0) '
            f'|> filter(fn: (r) => r._measurement == "engine_health" and r.dataset == "test" and r._field == "predicted_rul") '
            f'|> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last() '
            f'|> group() |> filter(fn: (r) => r._value < {crit}) |> count()'
        )
        crit_rows = [int(r.get_value()) for t in qapi.query(q_crit) for r in t.records]
        q_crit_count = crit_rows[0] if crit_rows else 0
        assert q_crit_count == len(fleet_crit_ids), f"Grafana q_crit={q_crit_count} != fleet CRITICAL={len(fleet_crit_ids)}"

    # 3. Grafana Alertmanager + rule evaluator instances (Alerting or Pending during `for: 2m` hold)
    g_user = env.get("GRAFANA_ADMIN_USER", "admin")
    g_pass = env.get("GRAFANA_ADMIN_PASSWORD", "admin")
    a_resp = requests.get(
        "http://127.0.0.1:3000/api/alertmanager/grafana/api/v2/alerts",
        auth=(g_user, g_pass),
        timeout=15,
    )
    assert a_resp.status_code == 200
    firing_ids = {
        int(a["labels"]["engine_id"])
        for a in a_resp.json()
        if a.get("status", {}).get("state") == "active"
        and str(a.get("labels", {}).get("engine_id", "")).isdigit()
    }
    assert firing_ids.issubset(fleet_crit_ids), f"Alertmanager fired for non-CRITICAL engines: {sorted(firing_ids - fleet_crit_ids)}"

    r_resp = requests.get(
        "http://127.0.0.1:3000/api/prometheus/grafana/api/v1/rules",
        auth=(g_user, g_pass),
        timeout=15,
    )
    assert r_resp.status_code == 200
    eval_ids = {
        int(al["labels"]["engine_id"])
        for g in r_resp.json().get("data", {}).get("groups", [])
        for r in g.get("rules", [])
        for al in r.get("alerts", [])
        if str(al.get("labels", {}).get("engine_id", "")).isdigit()
        and al.get("state") in ("firing", "pending", "Alerting", "Pending")
    }
    if eval_ids:
        assert eval_ids == fleet_crit_ids, f"Grafana rule alerts {sorted(eval_ids)} != CRITICAL {sorted(fleet_crit_ids)}"


def test_last_cycle_live_rmse_matches_official() -> None:
    """Assert last-cycle live RMSE matches official XGBoost RMSE (10.79 ± 0.05) and capped all-cycle RMSE is sane (§15.2)."""
    import json
    import math

    env = _load_env()
    bkt = env.get("INFLUX_BUCKET", "engine-metrics")
    org = env.get("INFLUX_ORG", "tdia2")
    tok = env.get("INFLUX_TOKEN", "")

    comp = json.loads((ROOT / "artifacts" / "reference_fd001" / "comparison.json").read_text(encoding="utf-8"))
    xgb_entry = comp.get("metrics", comp.get("models", {})).get("xgboost", {})
    official_rmse = float(xgb_entry.get("rmse", xgb_entry.get("clip_to_model_cap", {}).get("rmse", 10.79)))

    with InfluxDBClient(url="http://127.0.0.1:8086", token=tok, org=org, timeout=30_000) as c:
        qapi = c.query_api()
        q_last = (
            f'import "math"\n'
            f'from(bucket: "{bkt}") |> range(start: 0) '
            f'|> filter(fn: (r) => r._measurement == "engine_health" and r.dataset == "test" and r._field == "sq_error") '
            f'|> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last() '
            f'|> group() |> mean() |> map(fn: (r) => ({{r with _value: math.sqrt(x: r._value)}}))'
        )
        last_vals = [float(r.get_value()) for t in qapi.query(q_last) for r in t.records]
        assert len(last_vals) == 1, f"Expected 1 last-cycle RMSE value, got {last_vals}"
        live_last_rmse = last_vals[0]
        assert abs(live_last_rmse - official_rmse) <= 0.05, (
            f"Last-cycle live RMSE {live_last_rmse:.4f} differs from official {official_rmse:.4f} by > 0.05"
        )

        q_cap = (
            f'import "math"\n'
            f'from(bucket: "{bkt}") |> range(start: 0) '
            f'|> filter(fn: (r) => r._measurement == "engine_health" and r.dataset == "test" and r._field == "sq_error_capped") '
            f'|> group() |> mean() |> map(fn: (r) => ({{r with _value: math.sqrt(x: r._value)}}))'
        )
        cap_vals = [float(r.get_value()) for t in qapi.query(q_cap) for r in t.records]
        assert len(cap_vals) == 1, f"Expected 1 capped all-cycle RMSE value, got {cap_vals}"
        assert 5.0 <= cap_vals[0] <= 25.0, f"Unexpected capped all-cycle RMSE: {cap_vals[0]:.3f}"
