"""FastAPI real-time RUL prediction service for Project D1."""

from __future__ import annotations

from contextlib import asynccontextmanager
import collections
from datetime import datetime, timezone
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api.brand import PROJECT_NAME, PROJECT_SLOGAN
from api.maintenance import build_maintenance_plan, recommend_action
from ml.common.health import classify, load_thresholds
from ml.common.labels import USEFUL_SENSORS
from ml.lstm.predict import LSTMInferenceBundle
from ml.xgboost.predict import XGBoostInferenceBundle

ARTIFACT_DIR = Path(os.getenv("LSTM_ARTIFACT_DIR", "artifacts/lstm"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_MODEL_URI = os.getenv("MLFLOW_MODEL_URI", "models:/fd001_rul_champion@production")
PREFER_MLFLOW = os.getenv("PREFER_MLFLOW_REGISTRY", "1").lower() not in ("0", "false", "no")
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "auto").lower()
XGBOOST_MODEL_PATH = Path(os.getenv("XGBOOST_MODEL_PATH", "models/xgboost/final_ensemble"))
_THRESHOLDS = load_thresholds()
WARNING_THRESHOLD = float(_THRESHOLDS["warning"])
CRITICAL_THRESHOLD = float(_THRESHOLDS["critical"])


def _verify_api_key(x_api_key: str | None, authorization: str | None) -> None:
    expected = os.getenv("FASTAPI_API_KEY", "").strip()
    if not expected:
        return
    bearer = ""
    if authorization and authorization.lower().startswith("bearer "):
        bearer = authorization[7:].strip()
    if (x_api_key or "").strip() != expected and bearer != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        _load_bundle()
    except Exception as exc:
        print(f"[FastAPI] Startup model load deferred: {exc}")
    yield


app = FastAPI(
    title=f"{PROJECT_NAME} — Turbofan RUL Prediction API",
    description=f"{PROJECT_SLOGAN} — Real-time Remaining Useful Life (RUL) prediction for NASA C-MAPSS FD001.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/legacy", response_class=HTMLResponse, include_in_schema=False)
def legacy_engine_view():
    page = Path(__file__).with_name("engine.html").read_text(encoding="utf-8-sig")
    return page.replace("__GRAFANA_PORT__", str(int(os.getenv("GRAFANA_PORT", "3000"))))


_lock = threading.RLock()
_bundle: LSTMInferenceBundle | None = None
_kafka_producer = None
_alerts: collections.deque[dict[str, Any]] = collections.deque(maxlen=50)
_stats = {
    "predictions_total": 0,
    "warning_total": 0,
    "critical_total": 0,
    "reloads_total": 0,
    "avg_latency_ms": 0.0,
}


def _parse_mlflow_uri(model_uri: str) -> tuple[str | None, str | None]:
    """Parse models:/<name>@<alias> or models:/<name>/<version> into (name, alias_or_ver)."""
    if not model_uri.startswith("models:/"):
        return None, None
    rest = model_uri[len("models:/") :]
    if "@" in rest:
        name, alias = rest.split("@", 1)
        return name, alias
    if "/" in rest:
        name, ver = rest.split("/", 1)
        return name, ver
    return rest, None


def _load_from_mlflow(tracking_uri: str, model_uri: str):
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    reg_name, alias_or_ver = _parse_mlflow_uri(model_uri)
    version = None
    alias = None
    if reg_name and alias_or_ver:
        if "@" in model_uri:
            mv = client.get_model_version_by_alias(reg_name, alias_or_ver)
            version = str(mv.version)
            alias = alias_or_ver
        else:
            version = alias_or_ver

    dl_root = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri))
    manifest_matches = list(dl_root.rglob("model_manifest.json"))
    cfg_matches = list(dl_root.rglob("config.json"))
    if manifest_matches:
        bundle = XGBoostInferenceBundle(model_path=manifest_matches[0].parent)
    elif cfg_matches:
        bundle = LSTMInferenceBundle(artifact_dir=cfg_matches[0].parent, source=f"mlflow:{model_uri}")
    else:
        raise FileNotFoundError(f"Unrecognized MLflow bundle layout downloaded from {model_uri}")

    bundle.source = f"mlflow:{model_uri}"
    bundle.registry_info = {
        "registered_model": reg_name,
        "version": version,
        "alias": alias,
    }
    return bundle


def _load_bundle():
    global _bundle
    with _lock:
        if PREFER_MLFLOW and MODEL_BACKEND in ("auto", "xgboost", "mlflow"):
            try:
                _bundle = _load_from_mlflow(MLFLOW_TRACKING_URI, MLFLOW_MODEL_URI)
                return _bundle
            except Exception as exc:
                print(f"[FastAPI] MLflow load from {MLFLOW_MODEL_URI} failed ({exc}); falling back to local bundle")

        if MODEL_BACKEND in ("auto", "xgboost", "mlflow"):
            _bundle = XGBoostInferenceBundle(model_path=XGBOOST_MODEL_PATH)
            _bundle.registry_info = {"registered_model": None, "version": None, "alias": None}
        elif MODEL_BACKEND == "lstm" and (ARTIFACT_DIR / "result5.json").exists():
            from ml.lstm.candidate import StudyBundle
            _bundle = StudyBundle(ARTIFACT_DIR)
            _bundle.registry_info = {"registered_model": None, "version": None, "alias": None}
        elif MODEL_BACKEND == "lstm":
            _bundle = LSTMInferenceBundle.from_mlflow_or_local(
                mlflow_uri=MLFLOW_TRACKING_URI,
                model_uri=MLFLOW_MODEL_URI,
                fallback_dir=ARTIFACT_DIR,
                prefer_mlflow=PREFER_MLFLOW,
            )
            reg_name, alias_or_ver = _parse_mlflow_uri(MLFLOW_MODEL_URI)
            _bundle.registry_info = {
                "registered_model": reg_name if _bundle.source.startswith("mlflow:") else None,
                "version": None,
                "alias": alias_or_ver if (_bundle.source.startswith("mlflow:") and "@" in MLFLOW_MODEL_URI) else None,
            }
        else:
            raise ValueError("MODEL_BACKEND must be 'auto', 'mlflow', 'lstm', or 'xgboost'")
        return _bundle


def get_bundle() -> LSTMInferenceBundle:
    if _bundle is None:
        return _load_bundle()
    return _bundle


class CycleReading(BaseModel):
    cycle: int = Field(..., ge=1)
    setting_1: float = 0.0
    setting_2: float = 0.0
    setting_3: float = 100.0
    s2: float
    s3: float
    s4: float
    s7: float
    s8: float
    s9: float
    s11: float
    s12: float
    s13: float
    s14: float
    s15: float
    s17: float
    s20: float
    s21: float


class PredictRequest(BaseModel):
    engine_id: int = Field(..., ge=1)
    cycle: int = Field(..., ge=1)
    window: list[CycleReading] = Field(..., min_length=1)


class PredictResponse(BaseModel):
    engine_id: int
    cycle: int
    predicted_rul: float
    rul_low: float | None = None
    rul_high: float | None = None
    status: Literal["NORMAL", "WARNING", "CRITICAL"]
    status_code: int
    uncertainty_flag: str = ""
    recommended_action: str = "monitor"
    top_factors: list[dict[str, Any]] | None = None
    latency_ms: float
    model_type: str
    model_version: str


class TelemetryEnvelope(BaseModel):
    engine_id: int = Field(..., ge=1)
    cycle: int = Field(..., ge=1)
    setting_1: float
    setting_2: float
    setting_3: float
    sensors: dict[str, float]
    event_ts: float
    dataset: str = "test"


class TrajectoryPredictRequest(BaseModel):
    engine_id: int = Field(..., ge=1)
    target_cycles: list[int] = Field(..., min_length=1)
    window: list[CycleReading] = Field(..., min_length=1)


@app.post("/telemetry/publish")
def publish_telemetry(event: TelemetryEnvelope) -> dict:
    """Kafka producer bridge used by the validating Node-RED flow."""
    required = set(USEFUL_SENSORS)
    if set(event.sensors) != required:
        raise HTTPException(status_code=422, detail="sensors must contain exactly the 14 useful FD001 sensors")
    values = [event.setting_1, event.setting_2, event.setting_3, event.event_ts, *event.sensors.values()]
    if not all(math.isfinite(float(value)) for value in values):
        raise HTTPException(status_code=422, detail="Telemetry values must all be finite")
    try:
        from kafka import KafkaProducer
        global _kafka_producer
        if _kafka_producer is None:
            _kafka_producer = KafkaProducer(
                bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP", "localhost:9092"),
                value_serializer=lambda value: json.dumps(value, allow_nan=False).encode("utf-8"),
            )
        topic = os.getenv("KAFKA_TOPIC", "turbofan-telemetry")
        record = _kafka_producer.send(
            topic, key=str(event.engine_id).encode("utf-8"), value=event.model_dump()
        )
        record.get(timeout=10)
        return {"published": True, "topic": topic, "engine_id": event.engine_id, "cycle": event.cycle}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Kafka publish failed: {exc}") from exc


def _classify_health(rul: float, rul_low: float | None = None) -> tuple[Literal["NORMAL", "WARNING", "CRITICAL"], int, str]:
    d = classify(rul, rul_low, critical=CRITICAL_THRESHOLD, warning=WARNING_THRESHOLD)
    return d.status, d.status_code, d.uncertainty_flag


@app.get("/health")
def health() -> dict:
    try:
        bundle = get_bundle()
        reg = getattr(bundle, "registry_info", None) or {}
        return {
            "status": "ok",
            "model_type": bundle.config.get("model_type"),
            "model_version": bundle.config.get("model_version"),
            "registered_model": reg.get("registered_model"),
            "version": reg.get("version"),
            "alias": reg.get("alias"),
            "window_size": bundle.config.get("window_size"),
            "rul_cap": bundle.config.get("rul_cap"),
            "n_folds_loaded": len(bundle.models),
            "source": bundle.source,
            "artifact_dir": str(bundle.artifact_dir),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model not ready: {exc}") from exc


@app.get("/metrics")
def metrics() -> dict:
    with _lock:
        return dict(_stats)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, explain: bool = False) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        bundle = get_bundle()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model load failed: {exc}") from exc

    rows = [r.model_dump() for r in req.window]
    cycles = [row["cycle"] for row in rows]
    if len(set(cycles)) != len(cycles) or max(cycles) != req.cycle:
        raise HTTPException(status_code=422, detail="Duplicate cycle or inconsistent endpoint")
    df = pd.DataFrame(rows).sort_values("cycle")
    df["engine_id"] = req.engine_id

    missing = [s for s in USEFUL_SENSORS if s not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing sensor columns: {missing}")

    with _lock:
        if hasattr(bundle, "predict_with_uncertainty"):
            rul, rul_low, rul_high = bundle.predict_with_uncertainty(df)
        else:
            rul = bundle.predict_from_dataframe(df)
            rul_low, rul_high = None, None
        top_factors = bundle.explain_from_dataframe(df) if (explain and hasattr(bundle, "explain_from_dataframe")) else None
        model_type = str(bundle.config.get("model_type", "lstm"))

    status, status_code, uncertainty_flag = _classify_health(rul, rul_low)
    action = recommend_action(rul, critical=CRITICAL_THRESHOLD, warning=WARNING_THRESHOLD)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    with _lock:
        n = _stats["predictions_total"] + 1
        _stats["avg_latency_ms"] = round((_stats["avg_latency_ms"] * (n - 1) + latency_ms) / n, 2)
        _stats["predictions_total"] = n
        if status == "WARNING":
            _stats["warning_total"] += 1
        elif status == "CRITICAL":
            _stats["critical_total"] += 1

    return PredictResponse(
        engine_id=req.engine_id,
        cycle=req.cycle,
        predicted_rul=round(rul, 2),
        rul_low=round(rul_low, 2) if rul_low is not None else None,
        rul_high=round(rul_high, 2) if rul_high is not None else None,
        status=status,
        status_code=status_code,
        uncertainty_flag=uncertainty_flag,
        recommended_action=action,
        top_factors=top_factors,
        latency_ms=latency_ms,
        model_type=model_type,
        model_version=str(bundle.config.get("model_version", model_type)),
    )


@app.post("/reload")
def reload_model(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> dict:
    """Hot-reload the latest champion weights & scalers after MLOps retraining."""
    _verify_api_key(x_api_key, authorization)
    try:
        bundle = _load_bundle()
        with _lock:
            _stats["reloads_total"] += 1
            reloads = _stats["reloads_total"]
        return {
            "reloaded": True,
            "reloads_total": reloads,
            "model_type": bundle.config.get("model_type"),
            "window_size": bundle.config.get("window_size"),
            "n_folds_loaded": len(bundle.models),
            "source": bundle.source,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed: {exc}") from exc


@app.post("/predict/trajectory", response_model=list[PredictResponse])
def predict_trajectory(req: TrajectoryPredictRequest) -> list[PredictResponse]:
    """Batch-score multiple causal cycles of one engine in a single feature pass."""
    t0 = time.perf_counter()
    try:
        bundle = get_bundle()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model load failed: {exc}") from exc

    rows = [r.model_dump() for r in req.window]
    df = pd.DataFrame(rows).sort_values("cycle").reset_index(drop=True)
    df["engine_id"] = req.engine_id

    with _lock:
        model_type = str(bundle.config.get("model_type", "lstm"))
        model_version = str(bundle.config.get("model_version", model_type))
        if hasattr(bundle, "predict_trajectory_with_uncertainty"):
            pred_map = bundle.predict_trajectory_with_uncertainty(df, req.target_cycles)
        elif hasattr(bundle, "predict_trajectory"):
            pred_map = {c: (p, None, None) for c, p in bundle.predict_trajectory(df, req.target_cycles).items()}
        else:
            pred_map = {}
            for cyc in req.target_cycles:
                sub = df[df["cycle"] <= cyc]
                if not sub.empty:
                    pred_map[int(cyc)] = (bundle.predict_from_dataframe(sub), None, None)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = round(elapsed_ms / max(1, len(pred_map)), 2)
    responses: list[PredictResponse] = []
    for cyc in req.target_cycles:
        if int(cyc) not in pred_map:
            continue
        rul, rul_low, rul_high = pred_map[int(cyc)]
        status, status_code, uncertainty_flag = _classify_health(rul, rul_low)
        action = recommend_action(rul, critical=CRITICAL_THRESHOLD, warning=WARNING_THRESHOLD)
        with _lock:
            n = _stats["predictions_total"] + 1
            _stats["avg_latency_ms"] = round((_stats["avg_latency_ms"] * (n - 1) + per_item_ms) / n, 2)
            _stats["predictions_total"] = n
            if status == "WARNING":
                _stats["warning_total"] += 1
            elif status == "CRITICAL":
                _stats["critical_total"] += 1
        responses.append(
            PredictResponse(
                engine_id=req.engine_id,
                cycle=int(cyc),
                predicted_rul=round(float(rul), 2),
                rul_low=round(float(rul_low), 2) if rul_low is not None else None,
                rul_high=round(float(rul_high), 2) if rul_high is not None else None,
                status=status,
                status_code=status_code,
                uncertainty_flag=uncertainty_flag,
                recommended_action=action,
                latency_ms=per_item_ms,
                model_type=model_type,
                model_version=model_version,
            )
        )
    return responses


@app.post("/alerts")
def receive_alert(
    payload: dict[str, Any],
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> dict:
    """Receive Grafana webhook alert notifications (keeps last 50 in memory)."""
    _verify_api_key(x_api_key, authorization)
    entry = {
        "received_at": datetime.now(timezone.utc).isoformat(),
        "status": payload.get("status", "firing"),
        "title": payload.get("title", ""),
        "alerts": payload.get("alerts", []),
        "raw": payload,
    }
    with _lock:
        _alerts.appendleft(entry)
        total = len(_alerts)
    return {"accepted": True, "stored": total}


@app.get("/alerts")
def list_alerts() -> dict:
    """Return the most recent Grafana alerts (up to 50)."""
    with _lock:
        items = list(_alerts)
    return {"count": len(items), "alerts": items}


@app.get("/api/engines")
def list_engines(dataset: Literal["test", "train"] = "test") -> dict:
    """Return all FD001 engine IDs for the dataset with a `has_data` flag from InfluxDB."""
    data_file = Path("data") / f"{dataset}_FD001.txt"
    if data_file.exists():
        all_ids = sorted({int(p[0]) for line in data_file.read_text(encoding="utf-8").splitlines() if (p := line.split()) and p[0].isdigit()})
    else:
        all_ids = list(range(1, 101))

    present: set[int] = set()
    token = os.getenv("INFLUX_TOKEN", "")
    if token:
        try:
            from influxdb_client import InfluxDBClient

            with InfluxDBClient(
                url=os.getenv("INFLUX_URL", "http://localhost:8086"),
                token=token,
                org=os.getenv("INFLUX_ORG", "predictive-maintenance"),
                timeout=5_000,
            ) as client:
                bucket = os.getenv("INFLUX_BUCKET", "engine-metrics")
                flux = (
                    f'from(bucket: "{bucket}") |> range(start: 0) '
                    f'|> filter(fn: (r) => r._measurement == "engine_health" and r.dataset == "{dataset}" and r._field == "predicted_rul") '
                    f'|> keep(columns: ["engine_id"]) |> distinct(column: "engine_id")'
                )
                for tbl in client.query_api().query(flux):
                    for rec in tbl.records:
                        val = str(rec.get_value())
                        if val.isdigit():
                            present.add(int(val))
        except Exception as exc:
            print(f"[FastAPI] /api/engines InfluxDB query skipped: {exc}")

    return {
        "dataset": dataset,
        "total": len(all_ids),
        "with_data": len(present),
        "engines": [{"engine_id": eid, "has_data": eid in present} for eid in all_ids],
    }


def _influx_client():
    token = os.getenv("INFLUX_TOKEN", "")
    if not token:
        return None
    from influxdb_client import InfluxDBClient

    return InfluxDBClient(
        url=os.getenv("INFLUX_URL", "http://localhost:8086"),
        token=token,
        org=os.getenv("INFLUX_ORG", "predictive-maintenance"),
        timeout=8_000,
    )


@app.get("/api/fleet")
def get_fleet(dataset: Literal["test", "train"] = "test") -> dict:
    """Latest predicted RUL, cycle, and health status per engine (D1)."""
    engines: list[dict[str, Any]] = []
    client = _influx_client()
    if client is not None:
        try:
            with client:
                bucket = os.getenv("INFLUX_BUCKET", "engine-metrics")
                flux = (
                    f'from(bucket: "{bucket}") |> range(start: 0) '
                    f'|> filter(fn: (r) => r._measurement == "engine_health" and r.dataset == "{dataset}" '
                    f'and (r._field == "cycle" or r._field == "predicted_rul" or r._field == "rul_low" or r._field == "rul_high")) '
                    f'|> pivot(rowKey: ["_time", "engine_id", "status", "model_version"], columnKey: ["_field"], valueColumn: "_value") '
                    f'|> group(columns: ["engine_id"]) |> sort(columns: ["_time"]) |> last(column: "cycle")'
                )
                for tbl in client.query_api().query(flux):
                    for rec in tbl.records:
                        eid = rec.values.get("engine_id")
                        if not str(eid).isdigit():
                            continue
                        rul = float(rec.values.get("predicted_rul", 0.0))
                        rul_low = rec.values.get("rul_low")
                        rul_high = rec.values.get("rul_high")
                        engines.append({
                            "engine_id": int(eid),
                            "cycle": int(rec.values.get("cycle", 0)),
                            "predicted_rul": round(rul, 2),
                            "rul_low": round(float(rul_low), 2) if rul_low is not None else None,
                            "rul_high": round(float(rul_high), 2) if rul_high is not None else None,
                            "status": str(rec.values.get("status", _classify_health(rul, rul_low)[0])),
                            "model_version": str(rec.values.get("model_version", "")),
                            "time": rec.get_time().isoformat() if rec.get_time() else None,
                        })
        except Exception as exc:
            print(f"[FastAPI] /api/fleet query error: {exc}")

    plan = build_maintenance_plan(engines, critical=CRITICAL_THRESHOLD, warning=WARNING_THRESHOLD)
    rul_cap = 130
    try:
        rul_cap = int(get_bundle().config.get("rul_cap", 130))
    except Exception:
        pass
    return {
        "dataset": dataset,
        "count": len(plan),
        "grafana_port": int(os.getenv("GRAFANA_PORT", "3000")),
        "thresholds": {
            "critical": CRITICAL_THRESHOLD,
            "warning": WARNING_THRESHOLD,
            "rul_cap": rul_cap,
        },
        "engines": plan,
    }


@app.get("/api/maintenance-plan")
def get_maintenance_plan(dataset: Literal["test", "train"] = "test") -> dict:
    """Engines sorted by conservative `rul_low` with recommended maintenance actions (F7)."""
    fleet = get_fleet(dataset=dataset)
    return {
        "dataset": dataset,
        "thresholds": fleet["thresholds"],
        "count": fleet["count"],
        "plan": fleet["engines"],
    }


@app.get("/api/engine/{engine_id}/history")
def get_engine_history(engine_id: int, dataset: Literal["test", "train"] = "test") -> dict:
    """RUL-vs-cycle trajectory for one engine (D1)."""
    points: list[dict[str, Any]] = []
    client = _influx_client()
    if client is not None:
        try:
            with client:
                bucket = os.getenv("INFLUX_BUCKET", "engine-metrics")
                flux = (
                    f'from(bucket: "{bucket}") |> range(start: 0) '
                    f'|> filter(fn: (r) => r._measurement == "engine_health" and r.dataset == "{dataset}" '
                    f'and r.engine_id == "{engine_id}" and (r._field == "cycle" or r._field == "predicted_rul" or r._field == "true_rul")) '
                    f'|> pivot(rowKey: ["_time", "engine_id"], columnKey: ["_field"], valueColumn: "_value") '
                    f'|> group() |> sort(columns: ["cycle"])'
                )
                seen: dict[int, dict[str, Any]] = {}
                for tbl in client.query_api().query(flux):
                    for rec in tbl.records:
                        cyc = rec.values.get("cycle")
                        rul = rec.values.get("predicted_rul")
                        if cyc is None or rul is None:
                            continue
                        item = {"cycle": int(cyc), "predicted_rul": round(float(rul), 2)}
                        if rec.values.get("true_rul") is not None:
                            item["true_rul"] = round(float(rec.values["true_rul"]), 2)
                        seen[int(cyc)] = item
                points = [seen[c] for c in sorted(seen)]
        except Exception as exc:
            print(f"[FastAPI] /api/engine/{engine_id}/history query error: {exc}")
    return {"engine_id": engine_id, "dataset": dataset, "points": points}


@app.get("/api/model-card")
def get_model_card() -> dict:
    """Champion metadata + dynamic comparison bars from generated artifacts (D1, never hardcoded in frontend)."""
    champion: dict[str, Any] = {}
    try:
        b = get_bundle()
        reg = getattr(b, "registry_info", None) or {}
        champion = {
            "model_type": b.config.get("model_type"),
            "model_version": b.config.get("model_version"),
            "registered_model": reg.get("registered_model"),
            "version": reg.get("version"),
            "alias": reg.get("alias"),
            "rul_cap": b.config.get("rul_cap"),
            "source": b.source,
        }
    except Exception:
        pass

    comparison: list[dict[str, Any]] = []
    comp_json = Path("artifacts/reference_fd001/comparison.json")
    if comp_json.exists():
        try:
            raw = json.loads(comp_json.read_text(encoding="utf-8"))
            models = raw.get("metrics", raw.get("models", {}))
            for key, label, cls in [
                ("xgboost", "XGBoost (5-fold)", ""),
                ("lstm_v7", "LSTM v7 (GPU)", "attention"),
                ("published_li_2018", "Li et al. 2018 (CNN)", "ref"),
                ("published_zheng_2017", "Zheng et al. 2017 (LSTM)", "ref"),
            ]:
                entry = models.get(key)
                if not isinstance(entry, dict):
                    continue
                rmse = entry.get("rmse")
                if rmse is None and isinstance(entry.get("clip_to_model_cap"), dict):
                    rmse = entry["clip_to_model_cap"].get("rmse")
                if rmse is not None:
                    comparison.append({"key": key, "label": label, "rmse": float(rmse), "cls": cls})
        except Exception:
            pass

    v7_path = Path("artifacts/lstm_v7/official.json")
    if v7_path.exists() and not any(c["key"] == "lstm_v7" for c in comparison):
        try:
            v7 = json.loads(v7_path.read_text(encoding="utf-8"))
            rmse = v7.get("official_test_cv20", {}).get("rmse")
            if rmse is not None:
                comparison.insert(1, {"key": "lstm_v7", "label": "LSTM v7 (GPU)", "rmse": float(rmse), "cls": "amber"})
        except Exception:
            pass

    return {"champion": champion, "comparison": comparison}


@app.get("/api/drift")
def get_latest_drift() -> dict:
    """Latest Evidently drift check written to InfluxDB (D1)."""
    out: dict[str, Any] = {"dataset_drift": 0, "drift_share": 0.0, "n_drifted": 0, "retrain_triggered": 0, "promoted": 0, "time": None}
    client = _influx_client()
    if client is not None:
        try:
            with client:
                bucket = os.getenv("INFLUX_BUCKET", "engine-metrics")
                flux = (
                    f'from(bucket: "{bucket}") |> range(start: 0) '
                    f'|> filter(fn: (r) => r._measurement == "drift") |> last()'
                )
                for tbl in client.query_api().query(flux):
                    for rec in tbl.records:
                        out[rec.get_field()] = rec.get_value()
                        if rec.get_time():
                            out["time"] = rec.get_time().isoformat()
        except Exception as exc:
            print(f"[FastAPI] /api/drift query error: {exc}")
    return out


_FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if (_FRONTEND_DIST / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
else:
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def fallback_engine_view():
        return legacy_engine_view()
