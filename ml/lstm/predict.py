"""Inference helper for serving single-model or K-fold ensemble LSTM in FastAPI / Kafka."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch

from ml.common.labels import USEFUL_SENSORS
from ml.lstm.model import RUL_LSTM


class LSTMInferenceBundle:
    """Loads saved LSTM weights (single or K-fold ensemble), config, and RegimeNormalizer(s)."""

    def __init__(self, artifact_dir: str | Path = "artifacts/lstm", device: str | None = None):
        art = Path(artifact_dir)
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
        """Predict scalar RUL from an already-normalized (window_size, 14) array."""
        x = torch.tensor(normalized_window, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            preds = [float(m(x).cpu().item()) for m in self.models]
        return float(np.clip(np.mean(preds), 0.0, float(self.config["rul_cap"])))
