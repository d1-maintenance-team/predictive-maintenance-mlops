"""Regime-aware sensor normalization and causal EMA feature builder for NASA C-MAPSS."""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from ml.common.labels import USEFUL_SENSORS


class RegimeNormalizer:
    """Normalizes sensors per operating regime (k=1 for FD001, k=6 for FD002/FD004)."""

    def __init__(
        self,
        n_regimes: int = 1,
        ema_span: int = 0,
        scaler_type: str = "standard",
        dual_ema_spans: tuple[int, ...] | None = None,
    ):
        self.n_regimes = n_regimes
        self.ema_span = ema_span
        self.scaler_type = scaler_type
        self.dual_ema_spans = dual_ema_spans
        self.kmeans = KMeans(n_clusters=n_regimes, random_state=42, n_init=10)
        self.scalers: dict[int, StandardScaler | MinMaxScaler] = {}

    def _make_scaler(self) -> StandardScaler | MinMaxScaler:
        if self.scaler_type == "minmax":
            return MinMaxScaler(feature_range=(-1.0, 1.0))
        return StandardScaler()

    def _apply_causal_ema(self, df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
        if self.dual_ema_spans:
            ordered = df.sort_values(["engine_id", "cycle"]) if "engine_id" in df.columns else df
            new_cols = {}
            for span in self.dual_ema_spans:
                if "engine_id" in ordered.columns:
                    smoothed = (
                        ordered.groupby("engine_id", sort=False)[sensors]
                        .transform(lambda s: s.ewm(span=span, adjust=False).mean())
                    )
                else:
                    smoothed = ordered[sensors].ewm(span=span, adjust=False).mean()
                for s in sensors:
                    new_cols[f"{s}_ema{span}"] = smoothed[s]
            return pd.concat([df, pd.DataFrame(new_cols, index=ordered.index).reindex(df.index)], axis=1)

        if self.ema_span and self.ema_span > 1:
            if "engine_id" in df.columns:
                df[sensors] = (
                    df.sort_values(["engine_id", "cycle"])
                    .groupby("engine_id", sort=False)[sensors]
                    .transform(lambda s: s.ewm(span=self.ema_span, adjust=False).mean())
                )
            else:
                df[sensors] = df[sensors].ewm(span=self.ema_span, adjust=False).mean()
        return df

    def get_feature_columns(self, sensors: list[str] = USEFUL_SENSORS) -> list[str]:
        if self.dual_ema_spans:
            return [f"{s}_ema{span}" for span in self.dual_ema_spans for s in sensors]
        return list(sensors)

    def fit_transform(self, df: pd.DataFrame, sensors: list[str] = USEFUL_SENSORS) -> pd.DataFrame:
        out = df.copy()
        out[sensors] = out[sensors].astype("float64")
        out["regime"] = self.kmeans.fit_predict(out[["setting_1", "setting_2", "setting_3"]])
        for r in range(self.n_regimes):
            mask = out["regime"] == r
            scaler = self._make_scaler()
            out.loc[mask, sensors] = scaler.fit_transform(out.loc[mask, sensors])
            self.scalers[r] = scaler
        return self._apply_causal_ema(out, sensors)

    def transform(self, df: pd.DataFrame, sensors: list[str] = USEFUL_SENSORS) -> pd.DataFrame:
        out = df.copy()
        out[sensors] = out[sensors].astype("float64")
        out["regime"] = self.kmeans.predict(out[["setting_1", "setting_2", "setting_3"]])
        for r in range(self.n_regimes):
            mask = out["regime"] == r
            if mask.any():
                out.loc[mask, sensors] = self.scalers[r].transform(out.loc[mask, sensors])
        return self._apply_causal_ema(out, sensors)
