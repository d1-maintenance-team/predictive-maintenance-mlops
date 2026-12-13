"""Generate ARGUS-X Grafana dashboards and alerting provisioning files (stdlib only)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.brand import PROJECT_NAME, PROJECT_SLOGAN  # noqa: E402
from ml.common.health import load_thresholds as _load_shared_thresholds  # noqa: E402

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
    cfg = _load_shared_thresholds()
    return int(float(cfg["critical"])), int(float(cfg["warning"]))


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


def stat(
    pid: int, title: str, query: str, unit: str, thresh: dict, pos: dict, desc: str, *,
    color_mode: str = "value", graph_mode: str = "none", links: list[dict] | None = None,
    mappings: list[dict] | None = None, fields_regex: str = "",
) -> dict:
    defaults: dict = {"unit": unit, "noValue": NO_VALUE, "thresholds": thresh}
    if links:
        defaults["links"] = links
    if mappings:
        defaults["mappings"] = mappings
    return {
        "id": pid, "type": "stat", "title": title, "description": desc, "gridPos": pos,
        "datasource": DS_REF, "targets": _flux(query),
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {"colorMode": color_mode, "graphMode": graph_mode, "reduceOptions": {"calcs": ["lastNotNull"], "fields": fields_regex, "values": False}},
    }


def xy(pid: int, title: str, query: str, crit: int, warn: int, pos: dict, desc: str) -> dict:
    return {
        "id": pid, "type": "xychart", "title": title, "description": desc, "gridPos": pos,
        "datasource": DS_REF, "targets": _flux(query),
        "fieldConfig": {"defaults": {"unit": "cycles", "noValue": NO_VALUE, "min": 0, "max": RUL_CAP, "color": {"mode": "palette-classic"}, "thresholds": _rul_thresh(crit, warn), "custom": {"show": "lines", "lineWidth": 2, "pointSize": {"fixed": 3}, "thresholdsStyle": {"mode": "area"}}}, "overrides": []},
        "options": {"mapping": "auto", "series": [{"x": {"matcher": {"id": "byName", "options": "cycle"}}, "y": {"matcher": {"id": "byName", "options": "predicted_rul"}}}], "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}},
    }


def bargauge(pid: int, title: str, query: str, crit: int, warn: int, pos: dict, desc: str) -> dict:
    return {
        "id": pid, "type": "bargauge", "title": title, "description": desc, "gridPos": pos,
        "datasource": DS_REF, "targets": _flux(query),
        "fieldConfig": {
            "defaults": {"unit": "cycles", "min": 0, "max": RUL_CAP, "noValue": NO_VALUE, "thresholds": _rul_thresh(crit, warn)},
            "overrides": [],
        },
        "options": {"orientation": "horizontal", "displayMode": "gradient", "reduceOptions": {"calcs": ["lastNotNull"], "fields": "/^_value$/", "values": True}, "showUnfilled": True},
    }


def table(pid: int, title: str, query: str, crit: int, warn: int, pos: dict, desc: str, *, link_engine: bool = True) -> dict:
    overrides = [
        {"matcher": {"id": "byName", "options": "predicted_rul"}, "properties": [{"id": "unit", "value": "cycles"}, {"id": "thresholds", "value": _rul_thresh(crit, warn)}, {"id": "custom.cellOptions", "value": {"type": "color-text"}}]},
        {"matcher": {"id": "byName", "options": "status"}, "properties": [{"id": "mappings", "value": [{"type": "value", "options": {"CRITICAL": {"color": "red", "index": 0}, "WARNING": {"color": "orange", "index": 1}, "NORMAL": {"color": "green", "index": 2}}}]}, {"id": "custom.cellOptions", "value": {"type": "color-background"}}]},
    ]
    if link_engine:
        overrides.append({
            "matcher": {"id": "byName", "options": "engine_id"},
            "properties": [{"id": "links", "value": [{"title": "Voir trajectoire moteur ${__value.raw}", "url": "/d/fleet-health?var-dataset=${dataset}&var-engine_id=${__value.raw}"}]}],
        })
    return {
        "id": pid, "type": "table", "title": title, "description": desc, "gridPos": pos,
        "datasource": DS_REF, "targets": _flux(query),
        "fieldConfig": {"defaults": {"noValue": NO_VALUE}, "overrides": overrides},
        "options": {"sortBy": [{"displayName": "predicted_rul", "desc": False}], "footer": {"enablePagination": True}},
    }


def maintenance_table(pid: int, title: str, query: str, crit: int, warn: int, pos: dict, desc: str) -> dict:
    overrides = [
        {"matcher": {"id": "byName", "options": "Priorité"}, "properties": [{"id": "custom.width", "value": 85}]},
        {
            "matcher": {"id": "byName", "options": "Moteur"},
            "properties": [
                {"id": "custom.width", "value": 95},
                {"id": "links", "value": [{"title": "Voir trajectoire moteur ${__value.raw}", "url": "/d/fleet-health?var-dataset=${dataset}&var-engine_id=${__value.raw}"}]},
            ],
        },
        {
            "matcher": {"id": "byName", "options": "RUL prédite"},
            "properties": [
                {"id": "unit", "value": "cycles"},
                {"id": "decimals", "value": 1},
                {"id": "thresholds", "value": _rul_thresh(crit, warn)},
                {"id": "custom.cellOptions", "value": {"type": "color-background", "mode": "basic"}},
            ],
        },
        {
            "matcher": {"id": "byName", "options": "État"},
            "properties": [
                {"id": "mappings", "value": [{"type": "value", "options": {"CRITICAL": {"color": "red", "index": 0}, "WARNING": {"color": "orange", "index": 1}, "NORMAL": {"color": "green", "index": 2}}}]},
                {"id": "custom.cellOptions", "value": {"type": "color-background", "mode": "basic"}},
            ],
        },
        {"matcher": {"id": "byName", "options": "Alerte depuis"}, "properties": [{"id": "unit", "value": "dateTimeFromNow"}]},
    ]
    return {
        "id": pid, "type": "table", "title": title, "description": desc, "gridPos": pos,
        "datasource": DS_REF, "targets": _flux(query),
        "fieldConfig": {"defaults": {"noValue": NO_VALUE}, "overrides": overrides},
        "options": {"sortBy": [{"displayName": "Priorité", "desc": False}], "footer": {"enablePagination": False}},
    }


def healthy_table(pid: int, title: str, query: str, crit: int, warn: int, pos: dict, desc: str) -> dict:
    """Companion of the maintenance queue: every selected engine above the warning threshold."""
    base = maintenance_table(pid, title, query, crit, warn, pos, desc)
    drop = {"Priorité", "Alerte depuis"}
    base["fieldConfig"]["overrides"] = [o for o in base["fieldConfig"]["overrides"] if o["matcher"]["options"] not in drop]
    base["fieldConfig"]["overrides"].append(
        {"matcher": {"id": "byName", "options": "Dernière mesure"}, "properties": [{"id": "unit", "value": "dateTimeFromNow"}]}
    )
    base["fieldConfig"]["defaults"] = {"noValue": "Aucun moteur sain dans la sélection"}
    base["options"]["sortBy"] = [{"displayName": "RUL prédite", "desc": False}]
    return base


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
    q_mon = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "predicted_rul") |> keep(columns: ["engine_id"]) |> group() |> distinct(column: "engine_id") |> count()'
    q_crit = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "predicted_rul") |> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last() |> group() |> filter(fn: (r) => r._value < {crit}.0) |> count()'
    q_low = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "predicted_rul") |> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last() |> group() |> min()'
    q_dr = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => r._measurement == "drift" and r._field == "decision_label") |> group(columns: ["_field"]) |> sort(columns: ["_time"]) |> last() |> keep(columns: ["_value"])'
    q_dr_scores = (
        f'from(bucket: "{BUCKET}") |> range(start: 0) '
        f'|> filter(fn: (r) => r._measurement == "drift" and r._field =~ /^score_s[0-9]+$/) '
        f'|> group(columns: ["_field"]) |> sort(columns: ["_time"]) |> last() '
        f'|> group() |> map(fn: (r) => ({{Capteur: r._field, _value: r._value}})) |> sort(columns: ["_value"], desc: true)'
    )
    q_dr_hist = f'from(bucket: "{BUCKET}") |> range(start: v.timeRangeStart, stop: v.timeRangeStop) |> filter(fn: (r) => r._measurement == "drift" and r._field == "n_drifted") |> group(columns: ["_field"]) |> sort(columns: ["_time"])'
    q_dr_win = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => r._measurement == "drift" and r._field == "window_rows") |> group(columns: ["_field"]) |> sort(columns: ["_time"]) |> last()'
    q_dr_ts = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => r._measurement == "drift" and r._field == "n_drifted") |> group(columns: ["_field"]) |> sort(columns: ["_time"]) |> last() |> map(fn: (r) => ({{r with _value: int(v: r._time) / 1000000}}))'
    q_rmse = f'import "math"\nfrom(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "sq_error_capped") |> group() |> mean() |> map(fn: (r) => ({{r with _value: math.sqrt(x: r._value)}}))'
    q_rmse_last = f'import "math"\nfrom(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "sq_error") |> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last() |> group() |> mean() |> map(fn: (r) => ({{r with _value: math.sqrt(x: r._value)}}))'
    q_xy = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and (r._field == "cycle" or r._field == "predicted_rul" or r._field == "true_rul" or r._field == "rul_low" or r._field == "rul_high")) |> pivot(rowKey: ["_time", "engine_id"], columnKey: ["_field"], valueColumn: "_value") |> group(columns: ["engine_id"]) |> sort(columns: ["cycle"]) |> keep(columns: ["engine_id", "cycle", "predicted_rul", "true_rul", "rul_low", "rul_high"])'
    q_bar = f'from(bucket: "{BUCKET}") |> range(start: 0) |> filter(fn: (r) => {ef} and r._field == "predicted_rul") |> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last() |> group() |> sort(columns: ["_value"]) |> limit(n: 20) |> map(fn: (r) => ({{Moteur: "Moteur " + r.engine_id, _value: r._value}}))'
    q_healthy = (
        f'import "math"\n'
        f'from(bucket: "{BUCKET}") |> range(start: 0) '
        f'|> filter(fn: (r) => {ef} and (r._field == "cycle" or r._field == "predicted_rul" or r._field == "rul_low" or r._field == "rul_high")) '
        f'|> pivot(rowKey: ["_time", "engine_id", "status", "model_version"], columnKey: ["_field"], valueColumn: "_value") '
        f'|> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last(column: "cycle") '
        f'|> group() |> filter(fn: (r) => r.predicted_rul >= {warn}.0) '
        f'|> sort(columns: ["predicted_rul"]) '
        f'|> map(fn: (r) => ({{'
        f'Moteur: r.engine_id, '
        f'"RUL prédite": r.predicted_rul, '
        f'Intervalle: string(v: int(v: math.round(x: r.rul_low))) + "–" + string(v: int(v: math.round(x: r.rul_high))) + " c.", '
        f'"Cycle actuel": r.cycle, '
        f'État: r.status, '
        f'"Marge avant surveillance": string(v: int(v: math.round(x: r.predicted_rul - {warn}.0))) + " cycles", '
        f'"Dernière mesure": r._time'
        f'}}))'
    )
    q_tbl = (
        f'import "math"\n'
        f'from(bucket: "{BUCKET}") |> range(start: 0) '
        f'|> filter(fn: (r) => {ef} and (r._field == "cycle" or r._field == "predicted_rul" or r._field == "rul_low" or r._field == "rul_high")) '
        f'|> pivot(rowKey: ["_time", "engine_id", "status", "model_version"], columnKey: ["_field"], valueColumn: "_value") '
        f'|> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last(column: "cycle") '
        f'|> group() |> filter(fn: (r) => r.predicted_rul < {warn}.0) '
        f'|> sort(columns: ["predicted_rul"]) '
        f'|> map(fn: (r) => ({{'
        f'_one: 1, '
        f'Moteur: r.engine_id, '
        f'"RUL prédite": r.predicted_rul, '
        f'Intervalle: string(v: int(v: math.round(x: r.rul_low))) + "–" + string(v: int(v: math.round(x: r.rul_high))) + " c.", '
        f'"Cycle actuel": r.cycle, '
        f'État: r.status, '
        f'"Action recommandée": if r.predicted_rul < {crit}.0 then "inspect now" else "plan within " + string(v: int(v: math.round(x: r.predicted_rul))) + " cycles", '
        f'"Alerte depuis": r._time'
        f'}})) '
        f'|> cumulativeSum(columns: ["_one"]) '
        f'|> rename(columns: {{_one: "Priorité"}})'
    )

    drift_mappings = [
        {"type": "regex", "options": {"pattern": ".*Dérive détectée.*", "result": {"color": "red", "index": 0}}},
        {"type": "regex", "options": {"pattern": ".*Stable.*", "result": {"color": "green", "index": 1}}},
    ]
    banner = (
        f"**{PROJECT_NAME}** — *{PROJECT_SLOGAN}*\n\n"
        f"- **Seuils RUL :** Critique `< {crit}` cycles · À surveiller `{crit}–{warn}` cycles · Sain `≥ {warn}` cycles\n"
        f"- **Plafond RUL :** `{RUL_CAP}` cycles (= moteur sain) · **RMSE officielle (dernier cycle) :** `10.79` cycles\n"
        f"- **Où voir les alertes ?** File de maintenance ci-dessous · *Grafana › Alerting* (`/alerting/list`) · Webhook FastAPI `/alerts`"
    )
    panels = [
        text(1, f"{PROJECT_NAME} — Santé de la flotte", banner, {"h": 5, "w": 24, "x": 0, "y": 0}, "Légende des seuils RUL, plafond 130 et localisation des alertes."),
        stat(2, "Flotte", q_mon, "short", {"mode": "absolute", "steps": [{"color": "blue", "value": None}]}, {"h": 4, "w": 4, "x": 0, "y": 5}, "Nombre total de moteurs distincts ayant au moins une prédiction."),
        stat(3, "Critiques", q_crit, "short", {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "red", "value": 1}]}, {"h": 4, "w": 4, "x": 4, "y": 5}, f"Moteurs dont la RUL prédite est inférieure à {crit} cycles. Cliquer pour ouvrir la vue dédiée.", color_mode="background", links=[{"title": "Voir les moteurs critiques", "url": "/d/critical-engines?var-dataset=${dataset}"}]),
        stat(4, "RUL min", q_low, "cycles", _rul_thresh(crit, warn), {"h": 4, "w": 4, "x": 8, "y": 5}, "Plus faible RUL prédite sur la flotte (en cycles). Cliquer pour voir les moteurs critiques.", links=[{"title": "Ouvrir les moteurs critiques", "url": "/d/critical-engines?var-dataset=${dataset}"}]),
        stat(5, "Dérive", q_dr, "short", {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "orange", "value": 3}, {"color": "red", "value": 5}]}, {"h": 4, "w": 4, "x": 12, "y": 5}, "Statut Evidently sur 14 capteurs (seuil 30%). Cliquer pour voir les diagnostics.", mappings=drift_mappings, links=[{"title": "Voir le détail", "url": "/d/pipeline-diagnostics"}], fields_regex="/.*/"),
        stat(9, "RMSE direct (cap 130)", q_rmse, "cycles", {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "orange", "value": 15}, {"color": "red", "value": 25}]}, {"h": 4, "w": 4, "x": 16, "y": 5}, "RMSE direct (tous cycles, vérité plafonnée à 130 cycles, cohérente avec le plafond du modèle)."),
        stat(11, "RMSE dernier cycle", q_rmse_last, "cycles", {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "orange", "value": 13}, {"color": "red", "value": 16}]}, {"h": 4, "w": 4, "x": 20, "y": 5}, "RMSE sur le dernier cycle rejoué de chaque moteur (protocole officiel FD001 = 10.79 cycles)."),
        maintenance_table(8, "File de maintenance", q_tbl, crit, warn, {"h": 14, "w": 24, "x": 0, "y": 9}, "Moteurs critiques et à surveiller triés par RUL croissante (les moteurs sains sont listés juste en dessous). Cliquer sur un moteur pour isoler sa trajectoire."),
        healthy_table(16, "Moteurs sains (NORMAL)", q_healthy, crit, warn, {"h": 12, "w": 24, "x": 0, "y": 23}, f"Tous les moteurs sélectionnés dont la RUL prédite est ≥ {warn} cycles (aucune action requise), triés par RUL croissante : les premiers sont les prochains à passer en surveillance."),
        xy(6, "RUL prédite vs réelle selon le cycle", q_xy, crit, warn, {"h": 10, "w": 14, "x": 0, "y": 35}, "Trajectoire RUL (plafond 130 = moteur sain), bande d'incertitude (F2) et vérité terrain (F1)."),
        bargauge(7, "20 moteurs les plus urgents (plafond 130)", q_bar, crit, warn, {"h": 10, "w": 10, "x": 14, "y": 35}, "Les 20 moteurs les plus urgents triés par RUL croissante. La RUL est plafonnée à 130 cycles : un moteur à 130 est considéré sain."),
        {
            "id": 12, "type": "bargauge", "title": "Scores de dérive par capteur (Wasserstein vs seuil 0.8)",
            "description": "Distance de Wasserstein normalisée par capteur lors du dernier contrôle Evidently (seuil d'alerte = 0.8).",
            "gridPos": {"h": 8, "w": 12, "x": 0, "y": 45}, "datasource": DS_REF, "targets": _flux(q_dr_scores),
            "fieldConfig": {
                "defaults": {"unit": "short", "min": 0, "max": 2.5, "noValue": NO_VALUE, "thresholds": {"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "orange", "value": 0.6}, {"color": "red", "value": 0.8}]}},
                "overrides": [],
            },
            "options": {"orientation": "horizontal", "displayMode": "gradient", "reduceOptions": {"calcs": ["lastNotNull"], "fields": "/^_value$/", "values": True}, "showUnfilled": True},
        },
        timeseries(13, "Historique de dérive (capteurs en dérive)", q_dr_hist, "short", {"h": 8, "w": 8, "x": 12, "y": 45}, "Évolution du nombre de capteurs en dérive (seuil dataset = 5 / 14, soit 30 %)."),
        stat(14, "Dernier contrôle", q_dr_ts, "dateTimeFromNow", {"mode": "absolute", "steps": [{"color": "blue", "value": None}]}, {"h": 4, "w": 4, "x": 20, "y": 45}, "Horodatage relatif du dernier contrôle Evidently."),
        stat(15, "Taille fenêtre", q_dr_win, "short", {"mode": "absolute", "steps": [{"color": "blue", "value": None}]}, {"h": 4, "w": 4, "x": 20, "y": 49}, "Nombre d'observations capteurs dans la fenêtre analysée par Evidently."),
    ]
    return {
        "uid": "fleet-health", "title": f"{PROJECT_NAME} — Santé de la flotte", "description": HEADER_NOTE,
        "schemaVersion": 39, "version": 2, "style": "dark", "editable": True, "refresh": "5s",
        "time": {"from": "now-24h", "to": "now"}, "tags": ["argus-x", "fd001", "fleet"],
        "links": [
            {"title": "Moteurs critiques", "type": "link", "url": "/d/critical-engines", "icon": "exclamation-triangle"},
            {"title": "Diagnostics du pipeline", "type": "link", "url": "/d/pipeline-diagnostics", "icon": "bolt"},
        ],
        "templating": {"list": _variables(engine_ids)},
        "annotations": {"list": [
            {"name": "Dérive détectée", "datasource": DS_REF, "enable": True, "iconColor": "orange", "query": f'from(bucket: "{BUCKET}") |> range(start: v.timeRangeStart, stop: v.timeRangeStop) |> filter(fn: (r) => r._measurement == "drift" and r._field == "dataset_drift" and r._value == 1)'},
            {"name": "Nouveau modèle promu", "datasource": DS_REF, "enable": True, "iconColor": "green", "query": f'from(bucket: "{BUCKET}") |> range(start: v.timeRangeStart, stop: v.timeRangeStop) |> filter(fn: (r) => r._measurement == "drift" and r._field == "promoted" and r._value == 1)'},
            {"name": "Alertes RUL critique", "datasource": "-- Grafana --", "enable": True, "iconColor": "red", "type": "alert"},
        ]},
        "panels": panels,
    }


def build_critical_engines(crit: int, warn: int) -> dict:
    q_crit_tbl = (
        f'from(bucket: "{BUCKET}") |> range(start: 0) '
        f'|> filter(fn: (r) => r._measurement == "engine_health" and r.dataset == "${{dataset}}" '
        f'and (r._field == "cycle" or r._field == "predicted_rul" or r._field == "rul_low" or r._field == "rul_high")) '
        f'|> pivot(rowKey: ["_time", "engine_id", "status", "model_version"], columnKey: ["_field"], valueColumn: "_value") '
        f'|> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last(column: "cycle") '
        f'|> group() |> filter(fn: (r) => r.predicted_rul < {crit}.0) '
        f'|> map(fn: (r) => ({{engine_id: r.engine_id, cycle: r.cycle, predicted_rul: r.predicted_rul, rul_low: r.rul_low, rul_high: r.rul_high, status: r.status, action: "Inspecter", _time: r._time}})) '
        f'|> sort(columns: ["predicted_rul"])'
    )
    return {
        "uid": "critical-engines", "title": f"{PROJECT_NAME} — Moteurs critiques", "description": HEADER_NOTE,
        "schemaVersion": 39, "version": 1, "style": "dark", "editable": True, "refresh": "5s",
        "time": {"from": "now-24h", "to": "now"}, "tags": ["argus-x", "fd001", "critical"],
        "links": [{"title": "Retour Santé de la flotte", "type": "link", "url": "/d/fleet-health", "icon": "dashboard"}],
        "templating": {"list": [_variables([1])[0]]},
        "panels": [
            table(1, f"Moteurs critiques (RUL < {crit} cycles)", q_crit_tbl, crit, warn, {"h": 18, "w": 24, "x": 0, "y": 0}, "Vue dédiée des moteurs critiques avec cycle courant, RUL, bande d'incertitude et action recommandée."),
        ],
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
        "uid": "pipeline-diagnostics", "title": f"{PROJECT_NAME} — Diagnostics du pipeline", "description": HEADER_NOTE,
        "schemaVersion": 39, "version": 2, "style": "dark", "editable": True, "refresh": "10s",
        "time": {"from": "now-24h", "to": "now"}, "tags": ["argus-x", "fd001", "diagnostics"],
        "links": [{"title": "Santé de la flotte", "type": "link", "url": "/d/fleet-health", "icon": "dashboard"}],
        "templating": {"list": _variables(engine_ids)},
        "panels": panels,
    }


def build_alert_files(crit: int) -> dict[Path, str]:
    q = f'from(bucket: \\"{BUCKET}\\")\\n  |> range(start: 0)\\n  |> filter(fn: (r) => r._measurement == \\"engine_health\\" and r.dataset == \\"test\\" and r._field == \\"predicted_rul\\")\\n  |> keep(columns: [\\"_time\\", \\"_value\\", \\"_field\\", \\"engine_id\\"])\\n  |> group(columns: [\\"engine_id\\", \\"_field\\"])\\n  |> sort(columns: [\\"_time\\"])\\n  |> last()'
    rul_rule = (
        f"# {HEADER_NOTE}\napiVersion: 1\ndeleteRules:\n  - orgId: 1\n    uid: fd001-rul-below-25\ngroups:\n  - orgId: 1\n    name: argusx-engine-rul\n    folder: {PROJECT_NAME}\n    interval: 1m\n    rules:\n"
        f"      - uid: argusx-rul-critical\n        title: RUL critique inférieure à {crit} cycles\n        condition: C\n        for: 2m\n        noDataState: OK\n        execErrState: Error\n"
        f"        annotations:\n          summary: \"Moteur {{{{ $labels.engine_id }}}} en zone critique (RUL={{{{ $values.B }}}})\"\n"
        f"          description: \"La RUL prédite du moteur {{{{ $labels.engine_id }}}} est passée sous le seuil critique de {crit} cycles.\"\n"
        f"        labels:\n          severity: critical\n        data:\n"
        f"          - refId: A\n            relativeTimeRange: {{from: 86400, to: 0}}\n            datasourceUid: {DS_UID}\n            model: {{datasource: {{type: influxdb, uid: {DS_UID}}}, query: \"{q}\", rawQuery: true, refId: A, resultFormat: time_series, intervalMs: 1000, maxDataPoints: 43200}}\n"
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
        DASH_DIR / "critical-engines.json": json.dumps(build_critical_engines(crit, warn), indent=2, ensure_ascii=False) + "\n",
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
