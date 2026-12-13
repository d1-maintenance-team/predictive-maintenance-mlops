"""Unit and live-InfluxDB regression tests for generated Grafana dashboards (B1, G1-G6)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from infrastructure.grafana.build_dashboards import generate_all

ROOT = Path(__file__).resolve().parents[1]


def test_generated_grafana_provisioning_matches_committed_files() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "infrastructure" / "grafana" / "build_dashboards.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr or res.stdout
    for path, expected in generate_all().items():
        assert path.exists(), f"Missing generated file: {path}"
        assert path.read_text(encoding="utf-8") == expected


def test_fleet_health_stat_queries_return_single_table_single_row() -> None:
    """G1 + G2 + G3 regression: every stat panel query with engine=All returns <= 1 table, 1 row, and q_rmse is numeric."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        pytest.skip(".env missing")
    env = dict(line.split("=", 1) for line in env_path.read_text(encoding="utf-8").splitlines() if "=" in line and not line.startswith("#"))
    token = env.get("INFLUX_TOKEN", "")
    if not token:
        pytest.skip("INFLUX_TOKEN missing")
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")

    from influxdb_client import InfluxDBClient
    import json

    try:
        with InfluxDBClient(url="http://127.0.0.1:8086", token=token, org=env.get("INFLUX_ORG", "predictive-maintenance"), timeout=5_000) as c:
            if not c.ping():
                pytest.skip("InfluxDB unreachable")
            dash = json.loads((ROOT / "infrastructure" / "grafana" / "provisioning" / "dashboards" / "fleet-health.json").read_text(encoding="utf-8"))
            qapi = c.query_api()
            for panel in dash["panels"]:
                if panel.get("type") != "stat":
                    continue
                raw_q = panel["targets"][0]["query"]
                q = raw_q.replace("${dataset}", "test").replace("${engine_id:pipe}", ".+")
                tables = qapi.query(q)
                rows = [r.get_value() for t in tables for r in t.records]
                assert len(tables) <= 1, f"Stat '{panel['title']}' returned {len(tables)} tables (expected <= 1)"
                assert len(rows) <= 1, f"Stat '{panel['title']}' returned {len(rows)} rows (expected <= 1)"
                if panel["title"] == "Moteurs surveillés" and rows:
                    assert rows[0] == 100, f"Expected 100 monitored engines, got {rows[0]}"
                if panel["title"] == "RMSE en direct" and rows:
                    assert isinstance(rows[0], (int, float)) and rows[0] > 0
    except Exception as exc:
        if "ConnectionError" in type(exc).__name__ or "NewConnectionError" in str(exc):
            pytest.skip(f"InfluxDB unreachable: {exc}")
        raise
