"""Load a single XGBoost model or average a saved fold ensemble."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from .features import FEATURE_CONFIGS, feature_matrix, load_cmapss, make_features
from .model import load_model

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "xgboost" / "xgboost_fd001.json"


class XGBoostInferenceBundle:
    """Serving adapter matching the LSTM bundle's predict_from_dataframe interface."""

    def __init__(self, model_path=DEFAULT_MODEL):
        self.model_path = Path(model_path)
        self.models, self.metadata = _load_predictors(self.model_path)
        self.feature_config = self.metadata.get("feature_config", "baseline")
        self.config = {
            "model_type": "xgboost", "rul_cap": int(self.metadata.get("rul_cap", 125)),
            "feature_config": self.feature_config, "n_folds": len(self.models),
        }
        self.source = f"local:{self.model_path}"
        self.artifact_dir = self.model_path

    def predict_from_dataframe(self, window_df: pd.DataFrame) -> float:
        frame = window_df.copy()
        rename = {f"setting_{i}": f"setting{i}" for i in (1, 2, 3)}
        frame = frame.rename(columns=rename)
        # The live API carries only the 14 shared useful sensors. The seven
        # excluded constant channels are not model features, but the shared
        # FD001 raw schema validates their presence; neutral finite fillers
        # preserve the feature contract without introducing information.
        for sensor_id in range(1, 22):
            sensor = f"s{sensor_id}"
            if sensor not in frame.columns:
                frame[sensor] = 0.0
        engineered = make_features(frame, feature_config=self.feature_config)
        final = engineered.sort_values("cycle").tail(1)
        X = feature_matrix(final, feature_config=self.feature_config)
        raw = float(np.mean([model.predict(X)[0] for model in self.models]))
        return float(np.clip(raw, 0, self.config["rul_cap"]))


def _load_predictors(model_path: Path):
    if model_path.is_dir():
        single_model = model_path / "model.json"
        single_metadata = model_path / "xgboost_metadata.joblib"
        if single_model.exists():
            metadata = joblib.load(single_metadata) if single_metadata.exists() else {"feature_config": "baseline"}
            return [load_model(single_model)], metadata
        metadata_path = model_path / "fold_0_metadata.joblib"
        metadata = joblib.load(metadata_path)
        models = [load_model(path) for path in sorted(model_path.glob("fold_*.json"))]
        if not models:
            raise FileNotFoundError(f"No fold_*.json models in {model_path}")
        return models, metadata
    model = load_model(model_path)
    metadata_path = model_path.with_name("xgboost_metadata.joblib")
    metadata = joblib.load(metadata_path) if metadata_path.exists() else {}
    metadata.setdefault("feature_config", "baseline")
    return [model], metadata


def predict_frame(data: pd.DataFrame, model_path=DEFAULT_MODEL) -> pd.DataFrame:
    path = Path(model_path)
    models, metadata = _load_predictors(path)
    feature_config = metadata.get("feature_config", "baseline")
    if feature_config not in FEATURE_CONFIGS:
        raise ValueError(f"Model metadata has unsupported feature_config: {feature_config}")
    engineered = make_features(data, feature_config=feature_config)
    final_rows = engineered.groupby("engine_id", sort=True).tail(1).sort_values("engine_id")
    X = feature_matrix(final_rows, feature_config=feature_config)
    per_model = np.vstack([model.predict(X) for model in models])
    prediction = per_model.mean(axis=0)
    if "rul_cap" in metadata:
        rul_cap = float(metadata["rul_cap"])
        prediction = np.clip(prediction, 0, rul_cap)
    else:
        rul_cap = None
        prediction = np.maximum(prediction, 0)
    return pd.DataFrame({
        "engine_id": final_rows.engine_id.to_numpy(),
        "predicted_rul": prediction,
        "prediction_raw_ensemble": per_model.mean(axis=0),
        "fold_count": len(models),
        "rul_cap": rul_cap,
    })


def predict_file(input_path, model_path=DEFAULT_MODEL, output_path=None):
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
    parser.add_argument("--output", default=str(ROOT / "models" / "xgboost" / "predictions.csv"))
    args = parser.parse_args()
    print(predict_file(args.input, args.model, args.output).to_string(index=False))
