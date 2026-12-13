"""Enforce single brand constant PROJECT_NAME == 'ARGUS-X' and no leftover 'CycleLeft' strings (§14)."""

from __future__ import annotations

from pathlib import Path

from api.brand import PROJECT_NAME, PROJECT_SLOGAN

ROOT = Path(__file__).resolve().parents[1]

# Active source files that must never contain hardcoded 'CycleLeft'
ACTIVE_PATHS = [
    "api/main.py",
    "infrastructure/grafana/build_dashboards.py",
    "infrastructure/grafana/provisioning/dashboards/provider.yml",
    "infrastructure/grafana/provisioning/dashboards/fleet-health.json",
    "infrastructure/grafana/provisioning/dashboards/critical-engines.json",
    "infrastructure/grafana/provisioning/dashboards/pipeline-diagnostics.json",
    "infrastructure/grafana/provisioning/alerting/rul-critical.yml",
    "frontend/index.html",
    "frontend/src/i18n.ts",
    "README.md",
    "documentation/DEFENSE_NOTES.md",
    "scripts/demo.ps1",
    "scripts/demo_replay.ps1",
    "scripts/replay_all.ps1",
]


def test_brand_constants() -> None:
    assert PROJECT_NAME == "ARGUS-X"
    assert PROJECT_SLOGAN == "See Everything. Anticipate Failure."


def test_no_legacy_cycleleft_in_active_files() -> None:
    offenders = []
    for rel in ACTIVE_PATHS:
        p = ROOT / rel
        if p.exists() and "cycleleft" in p.read_text(encoding="utf-8", errors="ignore").lower():
            offenders.append(rel)
    assert not offenders, f"Legacy 'CycleLeft' found in active files: {offenders}"
