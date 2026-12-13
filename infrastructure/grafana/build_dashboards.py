"""Generate CycleLeft Grafana dashboards and alerting provisioning files (stdlib only)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROV_DIR = ROOT / "infrastructure" / "grafana" / "provisioning"
DASH_DIR, ALERT_DIR = PROV_DIR / "dashboards", PROV_DIR / "alerting"

BUCKET, DS_UID = "engine-metrics", "influxdb-fd001"
DS_REF = {"type": "influxdb", "uid": DS_UID}
HEADER_NOTE = "GENERATED — edit infrastructure/grafana/build_dashboards.py"
NO_VALUE = "En attente de données — lancez le replay"
RUL_CAP = 130


def _load_thresholds() -> tuple[int, int]:
    env_path = ROOT / ".env"
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    crit = int(float(os.getenv("RUL_CRITICAL", os.getenv("RUL_CRITICAL_THRESHOLD", "20"))))
    warn = int(float(os.getenv("RUL_WARNING", os.getenv("RUL_WARNING_THRESHOLD", "50"))))
    return crit, warn


def _engine_ids(filename: str) -> list[int]:
    path = ROOT / "data" / filename
    if not path.exists():
        return list(range(1, 101))
    ids = {int(p[0]) for line in path.read_text(encoding="utf-8").splitlines() if (p := line.split()) and p[0].isdigit()}
    return sorted(ids) if ids else list(range(1, 101))


def _flux(query: str) -> list[dict]:
    return [{"datasource": DS_REF, "query": query.strip(), "refId": "A"}]


def _rul_thresh(crit: int, warn: int) -> dict:
    return {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "orange", "value": crit}, {"color": "green", "value": warn}]}


def text(pid: int, title: str, content: str, pos: dict, desc: str) -> dict:
    return {"id": pid, "type": "text", "title": title, "description": desc, "gridPos": pos, "options": {"mode": "markdown", "content": content}}


def stat(pid: int, title: str, query: str, unit: str, thresh: dict, pos: dict, desc: str, *, color_mode: str = "value", graph_mode: str = "none") -> dict:
    return {
        "id": pid, "type": "stat", "title": title, "description": desc, "gridPos": pos,
        "datasource": DS_REF, "targets": _flux(query),
        "fieldConfig": {"defaults": {"unit": unit, "noValue": NO_VALUE, "thresholds": thresh}, "overrides": []},
        "options": {"colorMode": color_mode, "graphMode": graph_mode, "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}},
    }


def xy(pid: int, title: str, query: str, crit: int, warn: int, pos: dict, desc: str) -> dict:
    return {
        "id": pid, "type": "xychart", "title": title, "description": desc, "gridPos": pos,
        "datasource": DS_REF, "targets": _flux(query),
        "fieldConfig": {"defaults": {"unit": "short", "noValue": NO_VALUE, "min": 0, "max": RUL_CAP, "color": {"mode": "palette-classic"}, "thresholds": _rul_thresh(crit, warn), "custom": {"show": "lines", "lineWidth": 2, "pointSize": {"fixed": 3}, "thresholdsStyle": {"mode": "area"}}}, "overrides": []},
        "options": {"mapping": "auto", "series": [{"x": {"matcher": {"id": "byName", "options": "cycle"}}, "y": {"matcher": {"id": "byName", "options": "predicted_rul"}}}], "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}},
    }


def bargauge(pid: int, title: str, query: str, crit: int, warn: int, pos: dict, desc: str) -> dict:
    return {
        "id": pid, "type": "bargauge", "title": title, "description": desc, "gridPos": pos,
        "datasource": DS_REF, "targets": _flux(query),
        "fieldConfig": {"defaults": {"unit": "short", "min": 0, "max": RUL_CAP, "noValue": NO_VALUE, "thresholds": _rul_thresh(crit, warn)}, "overrides": []},
        "options": {"orientation": "horizontal", "displayMode": "gradient", "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}},
    }


def table(pid: int, title: str, query: str, crit: int, warn: int, pos: dict, desc: str) -> dict:
    return {
        "id": pid, "type": "table", "title": title, "description": desc, "gridPos": pos,
        "datasource": DS_REF, "targets": _flux(query),
        "fieldConfig": {
            "defaults": {"noValue": NO_VALUE},
            "overrides": [
                {"matcher": {"id": "byName", "options": "predicted_rul"}, "properties": [{"id": "thresholds", "value": _rul_thresh(crit, warn)}, {"id": "custom.cellOptions", "value": {"type": "color-text"}}]},
                {"matcher": {"id": "byName", "options": "status"}, "properties": [{"id": "mappings", "value": [{"type": "value", "options": {"CRITICAL": {"color": "red", "index": 0}, "WARNING": {"color": "orange", "index": 1}, "NORMAL": {"color": "green", "index": 2}}}]}, {"id": "custom.cellOptions", "value": {"type": "color-background"}}]},
            ],
        },
        "options": {"sortBy": [{"displayName": "predicted_rul", "desc": False}]},
    }


def timeseries(pid: int, title: str, query: str, unit: str, pos: dict, desc: str) -> dict:
    return {
        "id": pid, "type": "timeseries", "title": title, "description": desc, "gridPos": pos,
        "datasource": DS_REF, "targets": _flux(query),
        "fieldConfig": {"defaults": {"unit": unit, "noValue": NO_VALUE, "color": {"mode": "palette-classic"}}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}},
    }


def _row(pid: int, title: str, y: int, panels: list[dict]) -> dict:
    return {"id": pid, "type": "row", "title": title, "collapsed": True, "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}, "panels": panels}


def _variables(engine_ids: list[int]) -> list[dict]:
    return [
        {"name": "dataset", "label": "Jeu de données", "type": "custom", "query": "test,train", "current": {"selected": True, "text": "test", "value": "test"}, "options": [{"text": "test", "value": "test", "selected": True}, {"text": "train", "value": "train", "selected": False}], "multi": False, "includeAll": False},
        {"name": "engine_id", "label": "Moteur", "type": "custom", "query": ",".join(map(str, engine_ids)), "current": {"selected": True, "text": ["All"], "value": ["$__all"]}, "multi": True, "includeAll": True, "allValue": ".+"},
    ]


def build_fleet_health(crit: int, warn: int, engine_ids: list[int]) -> dict:
    ef = 'r._measurement == "engine_health" and r.dataset == "${dataset}" and r.engine_id =~ /^(${engine_id:pipe})$/'
    q_mon = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "predicted_rul") |> keep(columns: ["engine_id"]) |> distinct(column: "engine_id") |> count()'
    q_crit = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "predicted_rul") |> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last() |> group() |> filter(fn: (r) => r._value < {crit}.0) |> count()'
    q_low = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "predicted_rul") |> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last() |> group() |> min()'
    q_dr = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => r._measurement == "drift" and r._field == "n_drifted") |> last()'
    q_rmse = f'import "math"\nfrom(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "sq_error") |> group() |> mean() |> map(fn: (r) => ({{r with _value: math.sqrt(x: r._value)}}))'
    q_xy = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and (r._field == "cycle" or r._field == "predicted_rul" or r._field == "true_rul" or r._field == "rul_low" or r._field == "rul_high")) |> pivot(rowKey: ["_time", "engine_id"], columnKey: ["_field"], valueColumn: "_value") |> group(columns: ["engine_id"]) |> sort(columns: ["cycle"]) |> keep(columns: ["engine_id", "cycle", "predicted_rul", "true_rul", "rul_low", "rul_high"])'
    q_bar = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "predicted_rul") |> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last() |> keep(columns: ["engine_id", "_value"]) |> group() |> sort(columns: ["_value"])'
    q_tbl = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and (r._field == "cycle" or r._field == "predicted_rul" or r._field == "rul_low" or r._field == "rul_high")) |> pivot(rowKey: ["_time", "engine_id", "status", "model_version"], columnKey: ["_field"], valueColumn: "_value") |> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last(column: "cycle") |> group() |> keep(columns: ["engine_id", "cycle", "predicted_rul", "rul_low", "rul_high", "status", "model_version"]) |> sort(columns: ["predicted_rul"])'
    panels = [
        text(1, "CycleLeft — Santé de la flotte", f"**Chaque ligne correspond à un moteur.** RUL = cycles restants avant panne. **Vert** = sain (>= {warn}) · **Orange** = planifier maintenance ({crit}–{warn}) · **Rouge** = critique (< {crit}).", {"h": 3, "w": 24, "x": 0, "y": 0}, "Légende des seuils de santé RUL."),
        stat(2, "Moteurs surveillés", q_mon, "short", {"mode": "absolute", "steps": [{"color": "blue", "value": None}]}, {"h": 4, "w": 5, "x": 0, "y": 3}, "Nombre de moteurs distincts ayant au moins une prédiction."),
        stat(3, "Moteurs critiques", q_crit, "short", {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "red", "value": 1}]}, {"h": 4, "w": 5, "x": 5, "y": 3}, f"Nombre de moteurs dont la dernière RUL est inférieure à {crit} cycles.", color_mode="background"),
        stat(4, "RUL la plus basse", q_low, "short", _rul_thresh(crit, warn), {"h": 4, "w": 5, "x": 10, "y": 3}, "Plus faible RUL prédite actuellement sur la flotte sélectionnée."),
        stat(5, "Dérive (capteurs / 14)", q_dr, "short", {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "orange", "value": 3}, {"color": "red", "value": 5}]}, {"h": 4, "w": 5, "x": 15, "y": 3}, "Nombre de capteurs en dérive sur 14 mesuré par Evidently.", graph_mode="area"),
        stat(9, "RMSE en direct (test)", q_rmse, "short", {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "orange", "value": 15}, {"color": "red", "value": 25}]}, {"h": 4, "w": 4, "x": 20, "y": 3}, "RMSE en direct calculée uniquement à des fins de suivi (F1, vérité terrain jamais transmise au modèle)."),
        xy(6, "RUL prédite vs réelle selon le cycle", q_xy, crit, warn, {"h": 10, "w": 15, "x": 0, "y": 7}, "Évolution de la RUL prédite, bande d'incertitude (F2) et vérité terrain (F1) selon le cycle."),
        bargauge(7, "Dernière RUL par moteur", q_bar, crit, warn, {"h": 10, "w": 9, "x": 15, "y": 7}, "Dernière RUL prédite triée par urgence croissante."),
        table(8, "File de maintenance", q_tbl, crit, warn, {"h": 9, "w": 24, "x": 0, "y": 17}, "Moteurs triés par RUL croissante avec bande d'incertitude (F2), cycle, statut et version du modèle."),
    ]
    return {
        "uid": "fleet-health", "title": "CycleLeft — Santé de la flotte", "description": HEADER_NOTE,
        "schemaVersion": 39, "version": 1, "style": "dark", "editable": True, "refresh": "5s",
        "time": {"from": "now-24h", "to": "now"}, "tags": ["cycleleft", "fd001", "fleet"],
        "links": [{"title": "Diagnostics du pipeline", "type": "link", "url": "/d/pipeline-diagnostics", "icon": "bolt"}],
        "templating": {"list": _variables(engine_ids)},
        "annotations": {"list": [
            {"name": "Dérive détectée", "datasource": DS_REF, "enable": True, "iconColor": "orange", "query": f'from(bucket: "{BUCKET}") |> range(start: v.timeRangeStart, stop: v.timeRangeStop) |> filter(fn: (r) => r._measurement == "drift" and r._field == "dataset_drift" and r._value == 1)'},
            {"name": "Nouveau modèle promu", "datasource": DS_REF, "enable": True, "iconColor": "green", "query": f'from(bucket: "{BUCKET}") |> range(start: v.timeRangeStart, stop: v.timeRangeStop) |> filter(fn: (r) => r._measurement == "drift" and r._field == "promoted" and r._value == 1)'},
        ]},
        "panels": panels,
    }


def build_pipeline_diagnostics(engine_ids: list[int]) -> dict:
    ef = 'r._measurement == "engine_health" and r.dataset == "${dataset}" and r.engine_id =~ /^(${engine_id:pipe})$/'
    q_lat = f'from(bucket: "{BUCKET}") |> range(start: v.timeRangeStart, stop: v.timeRangeStop) |> filter(fn: (r) => {ef} and r._field == "latency_ms") |> aggregateWindow(every: 30s, fn: (column, tables=<-) => tables |> quantile(q: 0.95), createEmpty: false)'
    q_lag = f'from(bucket: "{BUCKET}") |> range(start: v.timeRangeStart, stop: v.timeRangeStop) |> filter(fn: (r) => {ef} and r._field == "event_lag_s")'
    q_ord = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => r._measurement == "engine_health" and (r._field == "out_of_order_fixed" or r._field == "duplicates_ignored" or r._field == "late_dropped"))'
    q_sen = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field =~ /^s[0-9]+$/)'
    q_pad = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "is_padded")'
    panels = [
        _row(1, "Latence (API p95 & délai événementiel)", 0, [
            timeseries(11, "Latence API p95 (ms)", q_lat, "ms", {"h": 8, "w": 12, "x": 0, "y": 1}, "Latence p95 de l'API FastAPI /predict sur la plage sélectionnée."),
            timeseries(12, "Délai événementiel (s)", q_lag, "s", {"h": 8, "w": 12, "x": 12, "y": 1}, "Écart entre l'horodatage capteur et la réception consommateur."),
        ]),
        _row(2, "Ordre des messages (défi A2)", 1, [timeseries(21, "Réordonnancements, doublons et rejets tardifs", q_ord, "short", {"h": 8, "w": 24, "x": 0, "y": 2}, "Compteurs cumulés du tampon roulant (EngineRollingBuffer).")]),
        _row(3, "Capteurs (14 séries)", 2, [timeseries(31, "Signaux des 14 capteurs utiles", q_sen, "short", {"h": 9, "w": 24, "x": 0, "y": 3}, "Évolution brute des 14 capteurs FD001 pour les moteurs sélectionnés.")]),
        _row(4, "Préchauffage des fenêtres", 3, [timeseries(41, "Fenêtre complétée (1) vs complète (0)", q_pad, "short", {"h": 7, "w": 24, "x": 0, "y": 4}, "Indique si la prédiction a utilisé un préchauffage court (< 40 cycles).")]),
    ]
    return {
        "uid": "pipeline-diagnostics", "title": "CycleLeft — Diagnostics du pipeline", "description": HEADER_NOTE,
        "schemaVersion": 39, "version": 1, "style": "dark", "editable": True, "refresh": "10s",
        "time": {"from": "now-24h", "to": "now"}, "tags": ["cycleleft", "fd001", "diagnostics"],
        "links": [{"title": "Santé de la flotte", "type": "link", "url": "/d/fleet-health", "icon": "dashboard"}],
        "templating": {"list": _variables(engine_ids)},
        "panels": panels,
    }


def build_alert_files(crit: int) -> dict[Path, str]:
    q = f'from(bucket: \\"{BUCKET}\\")\\n  |> range(start: 0)\\n  |> filter(fn: (r) => r._measurement == \\"engine_health\\" and r.dataset == \\"test\\" and r._field == \\"predicted_rul\\")\\n  |> keep(columns: [\\"_time\\", \\"_value\\", \\"_field\\", \\"engine_id\\"])\\n  |> group(columns: [\\"engine_id\\", \\"_field\\"])\\n  |> sort(columns: [\\"_time\\"])\\n  |> last()'
    rul_rule = (
        f"# {HEADER_NOTE}\napiVersion: 1\ndeleteRules:\n  - orgId: 1\n    uid: fd001-rul-below-25\ngroups:\n  - orgId: 1\n    name: cycleleft-engine-rul\n    folder: CycleLeft\n    interval: 1m\n    rules:\n"
        f"      - uid: cycleleft-rul-critical\n        title: RUL critique inférieure à {crit} cycles\n        condition: C\n        for: 2m\n        noDataState: OK\n        execErrState: Error\n"
        f"        annotations:\n          summary: \"Moteur {{{{ $labels.engine_id }}}} en zone critique (RUL={{{{ $values.B }}}})\"\n"
        f"          description: \"La RUL prédite du moteur {{{{ $labels.engine_id }}}} est passée sous le seuil critique de {crit} cycles.\"\n"
        f"        labels:\n          severity: critical\n        data:\n"
        f"          - refId: A\n            relativeTimeRange: {{from: 86400, to: 0}}\n            datasourceUid: {DS_UID}\n"
        f"            model: {{datasource: {{type: influxdb, uid: {DS_UID}}}, query: \"{q}\", rawQuery: true, refId: A, resultFormat: time_series, intervalMs: 1000, maxDataPoints: 43200}}\n"
        f"          - refId: B\n            datasourceUid: __expr__\n            relativeTimeRange: {{from: 0, to: 0}}\n            model: {{datasource: {{type: __expr__, uid: __expr__}}, expression: A, reducer: last, refId: B, type: reduce, settings: {{mode: dropNN}}}}\n"
        f"          - refId: C\n            datasourceUid: __expr__\n            relativeTimeRange: {{from: 0, to: 0}}\n            model: {{datasource: {{type: __expr__, uid: __expr__}}, expression: B, refId: C, type: threshold, conditions: [{{evaluator: {{params: [{crit}], type: lt}}, operator: {{type: and}}, query: {{params: [C]}}, reducer: {{type: last}}, type: query}}]}}\n"
    )
    cp = (
        f"# {HEADER_NOTE}\napiVersion: 1\ncontactPoints:\n  - orgId: 1\n    name: fastapi-alerts\n    receivers:\n"
        f"      - uid: fastapi-alerts-webhook\n        type: webhook\n        settings:\n"
        f"          url: http://fastapi:8000/alerts\n          httpMethod: POST\n"
        f"          authorization_scheme: Bearer\n          authorization_credentials: \"${{FASTAPI_API_KEY}}\"\n"
        f"        disableResolveMessage: false\n"
    )
    pol = f"# {HEADER_NOTE}\napiVersion: 1\npolicies:\n  - orgId: 1\n    receiver: fastapi-alerts\n    group_by: ['alertname', 'engine_id']\n    group_wait: 10s\n    group_interval: 1m\n    repeat_interval: 5m\n"
    return {ALERT_DIR / "rul-critical.yml": rul_rule, ALERT_DIR / "contact-points.yml": cp, ALERT_DIR / "notification-policies.yml": pol}


def generate_all() -> dict[Path, str]:
    crit, warn = _load_thresholds()
    ids = _engine_ids("test_FD001.txt")
    out: dict[Path, str] = {
        DASH_DIR / "fleet-health.json": json.dumps(build_fleet_health(crit, warn, ids), indent=2, ensure_ascii=False) + "\n",
        DASH_DIR / "pipeline-diagnostics.json": json.dumps(build_pipeline_diagnostics(ids), indent=2, ensure_ascii=False) + "\n",
    }
    out.update(build_alert_files(crit))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = generate_all()
    if args.check:
        bad = [str(p) for p, exp in outputs.items() if not p.exists() or p.read_text(encoding="utf-8") != exp]
        if bad:
            print("Dashboard provisioning drift detected:", bad, file=sys.stderr)
            return 1
        print(f"OK: {len(outputs)} generated Grafana files match exactly.")
        return 0
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
