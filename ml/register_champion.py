"""Register the champion model (fd001_rul_champion@production) and log the competing model in one MLflow experiment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = "D1-FD001-RUL"
CHAMPION_MODEL_NAME = "fd001_rul_champion"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def register_champion_and_challenger(
    *,
    xgb_bundle_dir: str | Path = ROOT / "models" / "xgboost" / "final_ensemble",
    lstm_artifact_dir: str | Path = ROOT / "artifacts" / "lstm",
    tracking_uri: str | None = None,
    experiment_name: str = EXPERIMENT_NAME,
    model_name: str = CHAMPION_MODEL_NAME,
    alias: str = "production",
) -> dict:
    import mlflow
    import mlflow.pyfunc
    from mlflow.tracking import MlflowClient

    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    xgb_path = Path(xgb_bundle_dir).resolve()
    lstm_path = Path(lstm_artifact_dir).resolve()
    if not xgb_path.exists():
        raise FileNotFoundError(f"XGBoost bundle directory not found: {xgb_path}")

    ref = _load_json(ROOT / "artifacts" / "reference_fd001" / "comparison.json")
    xgb_m = (ref.get("metrics", {}).get("xgboost", {}).get("clip_to_model_cap") or {})
    lstm_metrics_file = _load_json(lstm_path / "metrics.json")
    lstm_t = lstm_metrics_file.get("test", {})
    xgb_manifest = _load_json(xgb_path / "model_manifest.json")

    class _XGBoostChampionPyFunc(mlflow.pyfunc.PythonModel):
        def load_context(self, context):
            from ml.xgboost.predict import XGBoostInferenceBundle
            self.bundle = XGBoostInferenceBundle(context.artifacts["model_bundle"])

        def predict(self, context, model_input):
            if "engine_id" in model_input.columns:
                return [
                    self.bundle.predict_from_dataframe(group)
                    for _, group in model_input.groupby("engine_id", sort=True)
                ]
            return [self.bundle.predict_from_dataframe(model_input)]

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=uri)

    # 1. Log competing LSTM in the same experiment with identical metric keys for side-by-side comparison
    lstm_run_id = None
    if lstm_path.exists() and lstm_t:
        lstm_cfg = _load_json(lstm_path / "config.json")
        with mlflow.start_run(run_name="challenger_lstm_v6_5fold") as run:
            lstm_run_id = run.info.run_id
            mlflow.log_params({
                "model_family": "lstm",
                "model_type": str(lstm_cfg.get("model_type", "conv1d_bilstm_attention")),
                "rul_cap": int(lstm_cfg.get("rul_cap", 125)),
                "n_folds": int(lstm_cfg.get("n_folds", 5)),
                "window_size": int(lstm_cfg.get("window_size", 40)),
                "role": "challenger",
            })
            mlflow.log_metrics({
                "test_rmse": float(lstm_t["rmse"]),
                "test_mae": float(lstm_t["mae"]),
                "test_nasa_score": float(lstm_t["nasa_score"]),
                "test_overestimation_pct": float(lstm_t["overestimation_pct"]),
            })
            for fname in ("metrics.json", "config.json"):
                if (lstm_path / fname).exists():
                    mlflow.log_artifact(str(lstm_path / fname))

    # 2. Register 5-fold XGBoost ensemble as fd001_rul_champion and assign @production
    with mlflow.start_run(run_name="champion_xgboost_5fold") as run:
        xgb_run_id = run.info.run_id
        rul_cap = int(xgb_manifest.get("rul_cap", 130))
        mlflow.log_params({
            "model_family": "xgboost",
            "model_type": "xgboost",
            "model_version": str(xgb_manifest.get("model_version", "2.0.0-stage2-5fold")),
            "rul_cap": rul_cap,
            "n_folds": int(xgb_manifest.get("cv_folds", 5)),
            "feature_config": str(xgb_manifest.get("feature_config", "multiscale_ema_degradation")),
            "preprocessing_mode": str(xgb_manifest.get("preprocessing_mode", "regime_ema15")),
            "role": "champion",
        })
        if xgb_m:
            mlflow.log_metrics({
                "test_rmse": float(xgb_m["rmse"]),
                "test_mae": float(xgb_m["mae"]),
                "test_nasa_score": float(xgb_m["nasa_score"]),
                "test_overestimation_pct": float(xgb_m["overestimation_percentage"]),
            })
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=_XGBoostChampionPyFunc(),
            artifacts={"model_bundle": str(xgb_path)},
            registered_model_name=model_name,
        )

    versions = client.search_model_versions(f"name='{model_name}'")
    matches = [v for v in versions if v.run_id == info.run_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 version for run {info.run_id}, found {len(matches)}")
    champ_version = str(matches[0].version)

    # Tag the registered version so FastAPI and retraining know its model family and cap
    client.set_model_version_tag(model_name, champ_version, "model_family", "xgboost")
    client.set_model_version_tag(model_name, champ_version, "model_type", "xgboost")
    client.set_model_version_tag(model_name, champ_version, "rul_cap", str(rul_cap))
    client.set_model_version_tag(model_name, champ_version, "model_version", str(xgb_manifest.get("model_version", "2.0.0-stage2-5fold")))
    client.set_registered_model_alias(model_name, alias, champ_version)

    # 3. Ensure only ONE @production alias exists across all registered models
    for rm in client.search_registered_models():
        if rm.name == model_name:
            continue
        aliases = getattr(rm, "aliases", {}) or {}
        if alias in aliases:
            client.delete_registered_model_alias(rm.name, alias)

    return {
        "experiment": experiment_name,
        "registered_model": model_name,
        "version": champ_version,
        "alias": alias,
        "model_family": "xgboost",
        "rul_cap": rul_cap,
        "xgboost_run_id": xgb_run_id,
        "lstm_run_id": lstm_run_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xgb-bundle", default=str(ROOT / "models" / "xgboost" / "final_ensemble"))
    parser.add_argument("--lstm-artifacts", default=str(ROOT / "artifacts" / "lstm"))
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    parser.add_argument("--model-name", default=CHAMPION_MODEL_NAME)
    parser.add_argument("--alias", default="production")
    args = parser.parse_args()
    result = register_champion_and_challenger(
        xgb_bundle_dir=args.xgb_bundle,
        lstm_artifact_dir=args.lstm_artifacts,
        tracking_uri=args.tracking_uri,
        model_name=args.model_name,
        alias=args.alias,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
