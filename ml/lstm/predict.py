"""Inference & MLflow PyFunc bundle for serving the K-fold LSTM ensemble in FastAPI / Kafka."""

from __future__ import annotations

import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch

from ml.common.labels import USEFUL_SENSORS
from ml.lstm.model import RUL_LSTM


class LSTMInferenceBundle:
    """Loads saved LSTM weights (single or K-fold ensemble), config, and RegimeNormalizer(s)."""

    def __init__(
        self,
        artifact_dir: str | Path = "artifacts/lstm",
        device: str | None = None,
        source: str = "local",
    ):
        art = Path(artifact_dir)
        self.artifact_dir = art
        self.source = source
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.config = json.loads((art / "config.json").read_text(encoding="utf-8"))
        n_folds = int(self.config.get("n_folds", 1))

        self.models: list[RUL_LSTM] = []
        self.normalizers = []

        if n_folds > 1 and (art / "fold_0_lstm.pt").exists():
            for f in range(n_folds):
                self.normalizers.append(joblib.load(art / f"fold_{f}_normalizer.joblib"))
                m = self._build_model()
                m.load_state_dict(torch.load(art / f"fold_{f}_lstm.pt", map_location=self.device, weights_only=True))
                m.eval()
                self.models.append(m)
        else:
            self.normalizers.append(joblib.load(art / "normalizer.joblib"))
            m = self._build_model()
            m.load_state_dict(torch.load(art / "best_lstm.pt", map_location=self.device, weights_only=True))
            m.eval()
            self.models.append(m)

    @classmethod
    def from_mlflow_or_local(
        cls,
        mlflow_uri: str | None = None,
        model_uri: str = "models:/fd001_rul_lstm@production",
        fallback_dir: str | Path = "artifacts/lstm",
        prefer_mlflow: bool = True,
    ) -> "LSTMInferenceBundle":
        """Load the full 5-fold ensemble bundle directly from MLflow Registry, falling back to local disk."""
        tracking_uri = mlflow_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        if prefer_mlflow:
            try:
                import mlflow

                mlflow.set_tracking_uri(tracking_uri)
                dl_root = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri))
                cfg_matches = list(dl_root.rglob("config.json"))
                if cfg_matches:
                    return cls(artifact_dir=cfg_matches[0].parent, source=f"mlflow:{model_uri}")
            except Exception as exc:
                print(f"[Bundle] MLflow load from {model_uri} unavailable ({exc}); using local {fallback_dir}")
        return cls(artifact_dir=fallback_dir, source=f"local:{fallback_dir}")

    def _build_model(self) -> RUL_LSTM:
        return RUL_LSTM(
            n_features=self.config["n_features"],
            hidden_size=self.config["hidden_size"],
            num_layers=self.config["num_layers"],
            dropout=self.config["dropout"],
            bidirectional=self.config.get("bidirectional", True),
            use_conv=self.config.get("use_conv", True),
        ).to(self.device)

    def predict_from_dataframe(self, window_df: pd.DataFrame) -> float:
        """Predict scalar RUL from a raw window DataFrame of a single engine (auto-sorted & padded)."""
        feat_cols = self.config.get("feature_cols", USEFUL_SENSORS)
        w = int(self.config.get("window_size", 40))

        df = window_df.copy()
        if "cycle" in df.columns:
            df = df.sort_values("cycle").reset_index(drop=True)

        preds = []
        for m, norm in zip(self.models, self.normalizers):
            norm_df = norm.transform(df, sensors=USEFUL_SENSORS)
            seq = norm_df[feat_cols].to_numpy(dtype=np.float32)
            if len(seq) < w:
                pad = np.repeat(seq[:1], w - len(seq), axis=0)
                seq = np.vstack([pad, seq])
            seq = seq[-w:]
            x = torch.tensor(seq, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                preds.append(float(m(x).cpu().item()))
        return float(np.clip(np.mean(preds), 0.0, float(self.config["rul_cap"])))

    def predict_from_array(self, normalized_window: np.ndarray) -> float:
        """Predict scalar RUL from an already-normalized (window_size, n_features) array."""
        x = torch.tensor(normalized_window, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            preds = [float(m(x).cpu().item()) for m in self.models]
        return float(np.clip(np.mean(preds), 0.0, float(self.config["rul_cap"])))


def register_bundle_in_mlflow(
    artifact_dir: str | Path = "artifacts/lstm",
    tracking_uri: str = "http://localhost:5000",
    experiment_name: str = "D1-FD001-RUL",
    model_name: str = "fd001_rul_lstm",
    run_name: str | None = None,
    set_production_alias: bool = False,
) -> str | None:
    """Package and register the COMPLETE K-fold ensemble (all folds + normalizers) as an MLflow PyFunc model."""
    import mlflow
    import mlflow.pyfunc
    from mlflow.tracking import MlflowClient

    class _EnsemblePyFunc(mlflow.pyfunc.PythonModel):
        def load_context(self, context) -> None:
            self.bundle = LSTMInferenceBundle(artifact_dir=context.artifacts["bundle_dir"])

        def predict(self, context, model_input: pd.DataFrame) -> np.ndarray:
            if "engine_id" in model_input.columns:
                out = [
                    self.bundle.predict_from_dataframe(grp)
                    for _, grp in model_input.groupby("engine_id", sort=False)
                ]
                return np.asarray(out, dtype=np.float32)
            return np.asarray([self.bundle.predict_from_dataframe(model_input)], dtype=np.float32)

    art = Path(artifact_dir)
    config = json.loads((art / "config.json").read_text(encoding="utf-8"))
    metrics_data = json.loads((art / "metrics.json").read_text(encoding="utf-8")) if (art / "metrics.json").exists() else {}

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    rname = run_name or f"ensemble_k{config['n_folds']}_h{config['hidden_size']}_w{config['window_size']}"

    with mlflow.start_run(run_name=rname):
        mlflow.log_params({k: v for k, v in config.items() if not isinstance(v, list)})
        for split_key in ("val", "test"):
            for mk, mv in metrics_data.get(split_key, {}).items():
                if isinstance(mv, (int, float)):
                    mlflow.log_metric(f"{split_key}_{mk}", float(mv))
        for plot_name in ("pred_vs_true.png", "error_distribution.png", "metrics.json", "config.json"):
            p = art / plot_name
            if p.exists():
                mlflow.log_artifact(str(p))

        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=_EnsemblePyFunc(),
            artifacts={"bundle_dir": str(art)},
            registered_model_name=model_name,
        )

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    matches = [v for v in versions if v.run_id == info.run_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one registered version for run {info.run_id}")
    latest_ver = str(matches[0].version)
    if set_production_alias and latest_ver is not None:
        client.set_registered_model_alias(model_name, "production", latest_ver)
        print(f"[MLflow] Registered full {config['n_folds']}-fold bundle -> {model_name} v{latest_ver} (@production)")
    else:
        print(f"[MLflow] Registered full {config['n_folds']}-fold bundle -> {model_name} v{latest_ver} ( URI: {info.model_uri} )")
    return latest_ver
