"""Causal tabular feature transformations for C-MAPSS FD001."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.common.cmapss import RAW_COLUMNS, add_rul_labels, load_cmapss, validate_cmapss
from ml.common.labels import USEFUL_SENSORS

SENSORS = list(USEFUL_SENSORS)
BASE_FEATURES = ["cycle", "setting1", "setting2", "setting3"] + SENSORS
ROLLING_WINDOWS = (5, 15, 30)
MULTISCALE_FEATURES = [
    f"{sensor}_{stat}_{window}"
    for sensor in SENSORS
    for stat in ("mean", "std", "min", "max")
    for window in ROLLING_WINDOWS
] + [f"{sensor}_mean_diff_5_30" for sensor in SENSORS] + [f"{sensor}_slope_30" for sensor in SENSORS]
EMA_FEATURES = [f"{sensor}_ema_{span}" for sensor in SENSORS for span in (5, 15)]
EMA_DIFF_FEATURES = [f"{sensor}_ema_diff_5_15" for sensor in SENSORS]
DEGRADATION_FEATURES = [
    f"{sensor}_{suffix}"
    for sensor in SENSORS
    for suffix in ("deg_rate_5", "deg_rate_hist", "rel_hist_mean", "rel_hist_z")
]
_MULTISCALE_DEGRADATION = BASE_FEATURES + MULTISCALE_FEATURES + DEGRADATION_FEATURES
_FULL_CAUSAL = BASE_FEATURES + MULTISCALE_FEATURES + EMA_FEATURES + EMA_DIFF_FEATURES + DEGRADATION_FEATURES
FEATURE_CONFIGS = {
    "baseline": BASE_FEATURES,
    "multiscale": BASE_FEATURES + MULTISCALE_FEATURES,
    "multiscale_ema": BASE_FEATURES + MULTISCALE_FEATURES + EMA_FEATURES,
    "multiscale_degradation": _MULTISCALE_DEGRADATION,
    "multiscale_ema_degradation": _FULL_CAUSAL,
    "multiscale_degradation_no_cycle": [c for c in _MULTISCALE_DEGRADATION if c != "cycle"],
    "multiscale_ema_degradation_no_cycle": [c for c in _FULL_CAUSAL if c != "cycle"],
}
# Backwards-compatible names retained for existing callers and model metadata.
ROLLING_FEATURES = MULTISCALE_FEATURES + EMA_FEATURES
FEATURE_COLUMNS = FEATURE_CONFIGS["baseline"]

_SLOPE_WEIGHTS_CACHE: dict[int, np.ndarray] = {}


def _slope_weights(n: int) -> np.ndarray:
    weights = _SLOPE_WEIGHTS_CACHE.get(n)
    if weights is None:
        x = np.arange(n, dtype=np.float64)
        x -= x.mean()
        weights = x / np.dot(x, x)
        _SLOPE_WEIGHTS_CACHE[n] = weights
    return weights


def _slope(values: np.ndarray) -> float:
    y = np.asarray(values, dtype=np.float64)
    n = len(y)
    if n < 2:
        return 0.0
    return float(np.dot(_slope_weights(n), y))


def _rolling_slope_matrix(values: np.ndarray, window: int = 30) -> np.ndarray:
    """Compute exact trailing OLS slope over up to `window` points for a single engine."""
    n_rows, n_cols = values.shape
    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    if n_rows < 2:
        return out
    warmup_end = min(n_rows, window - 1)
    for idx in range(1, warmup_end):
        w = _slope_weights(idx + 1)
        out[idx] = w @ values[: idx + 1]
    if n_rows >= window:
        w = _slope_weights(window)
        windows = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)
        out[window - 1 :] = windows @ w
    return out


def make_features(data: pd.DataFrame, feature_config: str = "multiscale_ema") -> pd.DataFrame:
    """Build per-engine features from current and prior cycles only."""
    if feature_config not in FEATURE_CONFIGS:
        raise ValueError(f"Unknown feature_config {feature_config!r}; choose {sorted(FEATURE_CONFIGS)}")
    missing = [column for column in RAW_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing raw FD001 columns: {missing}")
    # Streaming inference commonly receives a retained tail window whose first
    # observed cycle is >1; ordering and duplicate validation still apply.
    out = validate_cmapss(data.loc[:, RAW_COLUMNS], require_contiguous_cycles=False)
    if feature_config == "baseline":
        return out

    use_ema = "ema" in feature_config
    use_deg = "degradation" in feature_config
    grouped = out.groupby("engine_id", sort=False)
    engineered: dict[str, np.ndarray] = {}

    # Compute exact 30-cycle trailing OLS slopes per engine in vectorized form.
    slope_all = np.zeros((len(out), len(SENSORS)), dtype=np.float64)
    sensor_block = out[SENSORS].to_numpy(dtype=np.float64)
    for _, idx in grouped.indices.items():
        slope_all[idx] = _rolling_slope_matrix(sensor_block[idx], window=30)

    if use_deg:
        obs_idx = grouped.cumcount().to_numpy(dtype=np.float64)
        elapsed_5 = np.minimum(obs_idx, 5.0)
        elapsed_hist = np.maximum(obs_idx, 1.0)

    for col_idx, sensor in enumerate(SENSORS):
        group = grouped[sensor]
        for window in ROLLING_WINDOWS:
            roll = group.rolling(window=window, min_periods=1)
            for stat in ("mean", "std", "min", "max"):
                values = getattr(roll, stat)()
                name = f"{sensor}_{stat}_{window}"
                engineered[name] = values.reset_index(level=0, drop=True).fillna(0.0).to_numpy()
        engineered[f"{sensor}_mean_diff_5_30"] = engineered[f"{sensor}_mean_5"] - engineered[f"{sensor}_mean_30"]
        engineered[f"{sensor}_slope_30"] = slope_all[:, col_idx]
        if use_ema:
            for span in (5, 15):
                engineered[f"{sensor}_ema_{span}"] = group.transform(
                    lambda values, span=span: values.ewm(span=span, adjust=False).mean()
                ).to_numpy()
            if use_deg:
                engineered[f"{sensor}_ema_diff_5_15"] = engineered[f"{sensor}_ema_5"] - engineered[f"{sensor}_ema_15"]
        if use_deg:
            raw_vals = out[sensor].to_numpy(dtype=np.float64)
            first_vals = group.transform("first").to_numpy(dtype=np.float64)
            lag5 = group.shift(5).to_numpy(dtype=np.float64)
            lag5 = np.where(np.isnan(lag5), first_vals, lag5)
            deg_rate_5 = np.where(obs_idx > 0, (raw_vals - lag5) / np.maximum(elapsed_5, 1.0), 0.0)
            exp_mean = group.expanding(min_periods=1).mean().reset_index(level=0, drop=True).to_numpy(dtype=np.float64)
            exp_std = group.expanding(min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0).to_numpy(dtype=np.float64)
            rel_hist_mean = raw_vals - exp_mean
            deg_rate_hist = np.where(obs_idx > 0, rel_hist_mean / elapsed_hist, 0.0)
            rel_hist_z = np.where(obs_idx > 0, rel_hist_mean / np.maximum(exp_std, 1e-6), 0.0)
            engineered[f"{sensor}_deg_rate_5"] = deg_rate_5
            engineered[f"{sensor}_deg_rate_hist"] = deg_rate_hist
            engineered[f"{sensor}_rel_hist_mean"] = rel_hist_mean
            engineered[f"{sensor}_rel_hist_z"] = rel_hist_z

    return pd.concat([out, pd.DataFrame(engineered, index=out.index)], axis=1)


def feature_matrix(data: pd.DataFrame, feature_config: str = "baseline") -> pd.DataFrame:
    """Return finite columns in deterministic configuration order."""
    if feature_config not in FEATURE_CONFIGS:
        raise ValueError(f"Unknown feature_config {feature_config!r}; choose {sorted(FEATURE_CONFIGS)}")
    columns = FEATURE_CONFIGS[feature_config]
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"Missing engineered features: {missing[:5]}")
    values = data.loc[:, columns].replace([np.inf, -np.inf], np.nan)
    if values.isna().any().any():
        raise ValueError("Engineered feature matrix contains missing/non-finite values")
    return values.astype(np.float32)


def transform_features(data: pd.DataFrame, feature_config: str = "baseline") -> tuple[pd.DataFrame, pd.DataFrame]:
    engineered = make_features(data, feature_config=feature_config)
    return engineered, feature_matrix(engineered, feature_config=feature_config)


__all__ = [
    "RAW_COLUMNS", "SENSORS", "BASE_FEATURES", "ROLLING_WINDOWS", "ROLLING_FEATURES",
    "FEATURE_COLUMNS", "FEATURE_CONFIGS", "load_cmapss", "validate_cmapss",
    "add_rul_labels", "make_features", "feature_matrix", "transform_features",
]
