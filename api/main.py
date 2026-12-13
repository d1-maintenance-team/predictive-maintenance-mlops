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
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from ml.common.labels import USEFUL_SENSORS
from ml.lstm.predict import LSTMInferenceBundle
from ml.xgboost.predict import XGBoostInferenceBundle

ARTIFACT_DIR = Path(os.getenv("LSTM_ARTIFACT_DIR", "artifacts/lstm"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_MODEL_URI = os.getenv("MLFLOW_MODEL_URI", "models:/fd001_rul_champion@production")
PREFER_MLFLOW = os.getenv("PREFER_MLFLOW_REGISTRY", "1").lower() not in ("0", "false", "no")
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "auto").lower()
XGBOOST_MODEL_PATH = Path(os.getenv("XGBOOST_MODEL_PATH", "models/xgboost/final_ensemble"))
WARNING_THRESHOLD = float(os.getenv("RUL_WARNING", os.getenv("RUL_WARNING_THRESHOLD", "50.0")))
CRITICAL_THRESHOLD = float(os.getenv("RUL_CRITICAL", os.getenv("RUL_CRITICAL_THRESHOLD", "20.0")))

@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        _load_bundle()
    except Exception as exc:
        print(f"[FastAPI] Startup model load deferred: {exc}")
    yield


app = FastAPI(
    title="D1 Turbofan RUL Prediction API",
    description="Real-time Remaining Useful Life (RUL) inference backed by Conv1D-BiLSTM-Attention (5-fold).",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def engine_view():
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
    status: Literal["NORMAL", "WARNING", "CRITICAL"]
    status_code: int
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


def _classify_health(rul: float) -> tuple[Literal["NORMAL", "WARNING", "CRITICAL"], int]:
    if rul < CRITICAL_THRESHOLD:
        return "CRITICAL", 2
    if rul < WARNING_THRESHOLD:
        return "WARNING", 1
    return "NORMAL", 0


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
def predict(req: PredictRequest) -> PredictResponse:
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
        rul = bundle.predict_from_dataframe(df)
        model_type = str(bundle.config.get("model_type", "lstm"))

    status, status_code = _classify_health(rul)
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
        status=status,
        status_code=status_code,
        latency_ms=latency_ms,
        model_type=model_type,
        model_version=str(bundle.config.get("model_version", model_type)),
    )


@app.post("/reload")
def reload_model() -> dict:
    """Hot-reload the latest champion weights & scalers after MLOps retraining."""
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
        if hasattr(bundle, "predict_trajectory"):
            pred_map = bundle.predict_trajectory(df, req.target_cycles)
        else:
            pred_map = {}
            for cyc in req.target_cycles:
                sub = df[df["cycle"] <= cyc]
                if not sub.empty:
                    pred_map[int(cyc)] = bundle.predict_from_dataframe(sub)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = round(elapsed_ms / max(1, len(pred_map)), 2)
    responses: list[PredictResponse] = []
    for cyc in req.target_cycles:
        if int(cyc) not in pred_map:
            continue
        rul = float(pred_map[int(cyc)])
        status, status_code = _classify_health(rul)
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
                predicted_rul=round(rul, 2),
                status=status,
                status_code=status_code,
                latency_ms=per_item_ms,
                model_type=model_type,
                model_version=model_version,
            )
        )
    return responses


@app.post("/alerts")
def receive_alert(payload: dict[str, Any]) -> dict:
    """Receive Grafana webhook alert notifications (keeps last 50 in memory)."""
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
