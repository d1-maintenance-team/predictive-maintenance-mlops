"""Unit tests verifying B1 generated Grafana dashboards and alerting files match build_dashboards.py."""

from __future__ import annotations

import json
from pathlib import Path

from infrastructure.grafana.build_dashboards import BUCKET, generate_all

ROOT = Path(__file__).resolve().parents[1]


def test_generated_grafana_files_match_committed() -> None:
    expected = generate_all()
    assert len(expected) == 5
    for path, content in expected.items():
        assert path.exists(), f"Missing generated file: {path}"
        assert path.read_text(encoding="utf-8") == content, (
            f"Generated Grafana artifact out of date: {path}. Run `python -m infrastructure.grafana.build_dashboards`."
        )


def test_fleet_health_dashboard_contract() -> None:
    dash = json.loads(
        (ROOT / "infrastructure" / "grafana" / "provisioning" / "dashboards" / "fleet-health.json").read_text(
            encoding="utf-8"
        )
    )
    assert dash["uid"] == "fleet-health"
    assert dash["style"] == "dark"
    assert "GENERATED" in dash["description"]
    assert dash["time"]["from"] == "now-24h"
    var_names = [v["name"] for v in dash["templating"]["list"]]
    assert var_names == ["dataset", "engine_id"]
    engine_var = next(v for v in dash["templating"]["list"] if v["name"] == "engine_id")
    ids = [int(x) for x in engine_var["query"].split(",")]
    assert ids == list(range(1, 101))
    assert BUCKET in json.dumps(dash)
