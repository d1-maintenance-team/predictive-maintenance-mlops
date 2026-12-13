"""Load a single XGBoost model or average a saved fold ensemble with matching preprocessing."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.common.cmapss import RAW_COLUMNS
from .features import FEATURE_CONFIGS, feature_matrix, load_cmapss, make_features
from .model import load_model
from .preprocessing import XGBoostPreprocessor

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "xgboost" / "final_ensemble"
LEGACY_BASELINE_MODEL = ROOT / "models" / "xgboost" / "xgboost_fd001.json"


def _normalize_raw_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Adapt streaming/API frames (setting_1..3, 14 sensors) to RAW_COLUMNS contract."""
    frame = data.copy()
    rename = {f"setting_{i}": f"setting{i}" for i in (1, 2, 3) if f"setting_{i}" in frame.columns}
    frame = frame.rename(columns=rename)
    for sensor_id in range(1, 22):
        sensor = f"s{sensor_id}"
        if sensor not in frame.columns:
            frame[sensor] = 0.0
    return frame


def _validate_feature_contract(metadata: dict) -> tuple[str, list[str]]:
    feature_config = metadata.get("feature_config", "baseline")
    if feature_config not in FEATURE_CONFIGS:
        raise ValueError(f"Model metadata has unsupported feature_config: {feature_config}")
    expected_cols = list(FEATURE_CONFIGS[feature_config])
    recorded_cols = metadata.get("feature_columns")
    if recorded_cols is not None and list(recorded_cols) != expected_cols:
        raise ValueError(
            f"Feature order mismatch for {feature_config!r}: "
            f"metadata has {len(recorded_cols)} cols vs expected {len(expected_cols)}"
        )
    return feature_config, expected_cols


def _load_predictors(model_path: Path):
    if model_path.is_dir():
        single_model = model_path / "model.json"
        single_metadata = model_path / "xgboost_metadata.joblib"
        if single_model.exists():
            metadata = joblib.load(single_metadata) if single_metadata.exists() else {"feature_config": "baseline"}
            norm_path = model_path / "normalizer.joblib"
            preps = [joblib.load(norm_path) if norm_path.exists() else XGBoostPreprocessor(mode=metadata.get("preprocessing_mode", "raw"))]
            return [load_model(single_model)], preps, metadata

        meta_candidates = [model_path / "xgboost_metadata.joblib", model_path / "fold_0_metadata.joblib"]
        meta_file = next((p for p in meta_candidates if p.exists()), None)
        if meta_file is None:
            raise FileNotFoundError(f"Missing metadata file in {model_path}")
        metadata = joblib.load(meta_file)
        fold_paths = sorted(model_path.glob("fold_*.json"))
        if not fold_paths:
            raise FileNotFoundError(f"No fold_*.json models in {model_path}")
        models = [load_model(p) for p in fold_paths]
        preps = []
        default_mode = metadata.get("preprocessing_mode", "raw")
        for idx in range(len(models)):
            norm_file = model_path / f"fold_{idx}_normalizer.joblib"
            preps.append(joblib.load(norm_file) if norm_file.exists() else XGBoostPreprocessor(mode=default_mode))
        return models, preps, metadata

    model = load_model(model_path)
    metadata_path = model_path.with_name("xgboost_metadata.joblib")
    metadata = joblib.load(metadata_path) if metadata_path.exists() else {}
    metadata.setdefault("feature_config", "baseline")
    norm_path = model_path.with_name("normalizer.joblib")
    preps = [joblib.load(norm_path) if norm_path.exists() else XGBoostPreprocessor(mode=metadata.get("preprocessing_mode", "raw"))]
    return [model], preps, metadata


class XGBoostInferenceBundle:
    """Serving adapter matching the LSTM bundle's predict_from_dataframe interface."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL):
        self.model_path = Path(model_path)
        self.models, self.preprocessors, self.metadata = _load_predictors(self.model_path)
        self.feature_config, self.feature_columns = _validate_feature_contract(self.metadata)
        self.preprocessing_mode = self.metadata.get("preprocessing_mode", "raw")
        manifest_path = self.model_path / "model_manifest.json" if self.model_path.is_dir() else self.model_path.with_name("model_manifest.json")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        self.config = {
            "model_type": "xgboost",
            "model_version": self.metadata.get("model_version", self.manifest.get("model_version", "1.0.0")),
            "rul_cap": int(self.metadata.get("rul_cap", 125)),
            "feature_config": self.feature_config,
            "preprocessing_mode": self.preprocessing_mode,
            "feature_count": len(self.feature_columns),
            "n_folds": len(self.models),
        }
        self.source = f"local:{self.model_path}"
        self.artifact_dir = self.model_path

    def predict_with_uncertainty(self, window_df: pd.DataFrame) -> tuple[float, float, float]:
        """Return (mean_rul, rul_low, rul_high) using ensemble mean ± 1.645 * std clipped to [0, cap]."""
        frame = _normalize_raw_frame(window_df)
        preprocessors = getattr(self, "preprocessors", None) or [XGBoostPreprocessor(mode="raw")] * len(self.models)

        preds = []
        for model, prep in zip(self.models, preprocessors):
            prepped = prep.transform(frame.loc[:, RAW_COLUMNS])
            engineered = make_features(prepped, feature_config=self.feature_config)
            final = engineered.sort_values("cycle").tail(1)
            X = feature_matrix(final, feature_config=self.feature_config)
            preds.append(float(model.predict(X)[0]))

        cap = float(self.config["rul_cap"])
        mean = float(np.mean(preds))
        std = float(np.std(preds)) if len(preds) > 1 else 0.0
        return (
            float(np.clip(mean, 0.0, cap)),
            float(np.clip(mean - 1.645 * std, 0.0, cap)),
            float(np.clip(mean + 1.645 * std, 0.0, cap)),
        )

    def predict_from_dataframe(self, window_df: pd.DataFrame) -> float:
        return self.predict_with_uncertainty(window_df)[0]

    def explain_from_dataframe(self, window_df: pd.DataFrame, top_k: int = 3) -> list[dict[str, object]]:
        """Aggregate built-in XGBoost TreeSHAP contributions per raw sensor (F3)."""
        import re
        import xgboost as xgb
        from ml.common.sensors import describe_sensor

        frame = _normalize_raw_frame(window_df)
        preprocessors = getattr(self, "preprocessors", None) or [XGBoostPreprocessor(mode="raw")] * len(self.models)
        sensor_totals: dict[str, float] = {}
        for model, prep in zip(self.models, preprocessors):
            prepped = prep.transform(frame.loc[:, RAW_COLUMNS])
            engineered = make_features(prepped, feature_config=self.feature_config)
            final = engineered.sort_values("cycle").tail(1)
            X = feature_matrix(final, feature_config=self.feature_config)
            cols = list(X.columns)
            dmat = xgb.DMatrix(X.to_numpy(dtype=np.float32), feature_names=cols)
            contribs = model.get_booster().predict(dmat, pred_contribs=True)[0, :-1]
            for col, val in zip(cols, contribs):
                m = re.match(r"^(s\d+)(?:_|$)", str(col))
                if m:
                    sid = m.group(1)
                    sensor_totals[sid] = sensor_totals.get(sid, 0.0) + float(val) / len(self.models)

        ranked = sorted(sensor_totals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        out = []
        for sid, eff in ranked:
            meta = describe_sensor(sid)
            out.append({
                "sensor": sid,
                "effect": round(float(eff), 2),
                "name": meta["name"],
                "unit": meta["unit"],
                "description": meta["description"],
            })
        return out

    def predict_trajectory_with_uncertainty(
        self, window_df: pd.DataFrame, target_cycles: list[int]
    ) -> dict[int, tuple[float, float, float]]:
        """Vectorized causal inference returning {cycle: (mean, rul_low, rul_high)}."""
        frame = _normalize_raw_frame(window_df).sort_values("cycle").reset_index(drop=True)
        preprocessors = getattr(self, "preprocessors", None) or [XGBoostPreprocessor(mode="raw")] * len(self.models)
        target_set = set(int(c) for c in target_cycles)
        mask = frame["cycle"].isin(target_set).to_numpy()
        if not mask.any():
            return {}

        preds_all = []
        for model, prep in zip(self.models, preprocessors):
            prepped = prep.transform(frame.loc[:, RAW_COLUMNS])
            engineered = make_features(prepped, feature_config=self.feature_config)
            X = feature_matrix(engineered.loc[mask], feature_config=self.feature_config)
            preds_all.append(model.predict(X))

        cap = float(self.config["rul_cap"])
        stacked = np.vstack(preds_all)
        means = np.clip(np.mean(stacked, axis=0), 0.0, cap)
        stds = np.std(stacked, axis=0) if stacked.shape[0] > 1 else np.zeros_like(means)
        lows = np.clip(means - 1.645 * stds, 0.0, cap)
        highs = np.clip(means + 1.645 * stds, 0.0, cap)
        cycles_out = frame.loc[mask, "cycle"].astype(int).to_numpy()
        return {int(c): (float(m), float(lo), float(hi)) for c, m, lo, hi in zip(cycles_out, means, lows, highs)}

    def predict_trajectory(self, window_df: pd.DataFrame, target_cycles: list[int]) -> dict[int, float]:
        return {c: vals[0] for c, vals in self.predict_trajectory_with_uncertainty(window_df, target_cycles).items()}


def predict_frame(data: pd.DataFrame, model_path: str | Path = DEFAULT_MODEL) -> pd.DataFrame:
    path = Path(model_path)
    models, preprocessors, metadata = _load_predictors(path)
    feature_config, _ = _validate_feature_contract(metadata)
    norm_frame = _normalize_raw_frame(data)

    per_model = []
    engine_ids = None
    for model, prep in zip(models, preprocessors):
        prepped = prep.transform(norm_frame.loc[:, RAW_COLUMNS])
        engineered = make_features(prepped, feature_config=feature_config)
        final_rows = engineered.groupby("engine_id", sort=True).tail(1).sort_values("engine_id")
        if engine_ids is None:
            engine_ids = final_rows.engine_id.to_numpy()
        X = feature_matrix(final_rows, feature_config=feature_config)
        per_model.append(model.predict(X))

    stacked = np.vstack(per_model)
    raw_ensemble = stacked.mean(axis=0)
    if "rul_cap" in metadata:
        rul_cap = float(metadata["rul_cap"])
        prediction = np.clip(raw_ensemble, 0, rul_cap)
    else:
        rul_cap = None
        prediction = np.maximum(raw_ensemble, 0)

    return pd.DataFrame({
        "engine_id": engine_ids,
        "predicted_rul": prediction,
        "prediction_clip_zero": np.maximum(raw_ensemble, 0),
        "prediction_raw_ensemble": raw_ensemble,
        "fold_count": len(models),
        "rul_cap": rul_cap,
    })


def predict_with_latency(data: pd.DataFrame, model_path: str | Path = DEFAULT_MODEL) -> tuple[pd.DataFrame, dict[str, float]]:
    t0 = time.perf_counter()
    preds = predict_frame(data, model_path=model_path)
    total_ms = (time.perf_counter() - t0) * 1000.0
    n_engines = max(1, len(preds))
    return preds, {
        "total_batch_latency_ms": round(total_ms, 3),
        "mean_per_engine_latency_ms": round(total_ms / n_engines, 3),
    }


def predict_file(input_path, model_path: str | Path = DEFAULT_MODEL, output_path=None):
    predictions = predict_frame(load_cmapss(input_path), model_path=model_path)
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(output_path, index=False)
    return predictions


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", default=str(ROOT / "data" / "test_FD001.txt"))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--output", default=str(ROOT / "models" / "xgboost" / "final_test_predictions.csv"))
    args = parser.parse_args()
    print(predict_file(args.input, args.model, args.output).to_string(index=False))
