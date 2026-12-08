"""Leak-free preprocessing wrappers for C-MAPSS FD001 XGBoost pipelines."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from ml.common.cmapss import RAW_COLUMNS, validate_cmapss
from ml.common.labels import USEFUL_SENSORS
from ml.common.preprocessing import RegimeNormalizer

PREPROCESSING_MODES = (
    "raw",
    "regime_standard",
    "regime_minmax",
    "regime_ema15",
    "raw_ema15",
)


@dataclass
class XGBoostPreprocessor:
    """Wraps RegimeNormalizer for FD001 tables using training-only fitting."""

    mode: str = "raw"
    n_regimes: int = 1
    sensors: tuple[str, ...] = tuple(USEFUL_SENSORS)

    def __post_init__(self) -> None:
        if self.mode not in PREPROCESSING_MODES:
            raise ValueError(f"Unknown preprocessing mode {self.mode!r}; choose {PREPROCESSING_MODES}")
        self.normalizer: RegimeNormalizer | None = None
        if self.mode == "regime_standard":
            self.normalizer = RegimeNormalizer(n_regimes=self.n_regimes, ema_span=0, scaler_type="standard")
        elif self.mode == "regime_minmax":
            self.normalizer = RegimeNormalizer(n_regimes=self.n_regimes, ema_span=0, scaler_type="minmax")
        elif self.mode == "regime_ema15":
            self.normalizer = RegimeNormalizer(n_regimes=self.n_regimes, ema_span=15, scaler_type="standard")
        self._fitted = self.mode in ("raw", "raw_ema15")

    def _to_regime_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        rename = {f"setting{i}": f"setting_{i}" for i in (1, 2, 3) if f"setting{i}" in df.columns}
        return df.rename(columns=rename)

    def _from_regime_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        rename = {f"setting_{i}": f"setting{i}" for i in (1, 2, 3) if f"setting_{i}" in df.columns}
        out = df.rename(columns=rename)
        if "regime" in out.columns:
            out = out.drop(columns=["regime"])
        return out

    def _apply_raw_ema(self, df: pd.DataFrame, span: int = 15) -> pd.DataFrame:
        out = df.sort_values(["engine_id", "cycle"], kind="stable").copy()
        sensor_list = list(self.sensors)
        out[sensor_list] = out[sensor_list].astype("float64")
        out[sensor_list] = (
            out.groupby("engine_id", sort=False)[sensor_list]
            .transform(lambda s: s.ewm(span=span, adjust=False).mean())
        )
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit preprocessing parameters on training engines only and transform them."""
        validated = validate_cmapss(train_df.loc[:, RAW_COLUMNS], require_contiguous_cycles=False)
        if self.mode == "raw":
            return validated
        if self.mode == "raw_ema15":
            return self._apply_raw_ema(validated, span=15)
        assert self.normalizer is not None
        adapted = self._to_regime_columns(validated)
        transformed = self.normalizer.fit_transform(adapted, sensors=list(self.sensors))
        self._fitted = True
        return self._from_regime_columns(transformed)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply previously fit preprocessing parameters to validation/test/inference data."""
        if not self._fitted:
            raise RuntimeError("XGBoostPreprocessor must be fit on training data before transform()")
        validated = validate_cmapss(df.loc[:, RAW_COLUMNS], require_contiguous_cycles=False)
        if self.mode == "raw":
            return validated
        if self.mode == "raw_ema15":
            return self._apply_raw_ema(validated, span=15)
        assert self.normalizer is not None
        adapted = self._to_regime_columns(validated)
        transformed = self.normalizer.transform(adapted, sensors=list(self.sensors))
        return self._from_regime_columns(transformed)
