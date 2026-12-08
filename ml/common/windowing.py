"""Per-engine sliding window builders for NASA C-MAPSS time series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.common.labels import USEFUL_SENSORS


def create_engine_windows(
    df: pd.DataFrame,
    window_size: int = 30,
    sensors: list[str] = USEFUL_SENSORS,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (N, window_size, num_sensors) windows strictly inside each engine_id."""
    X, y = [], []
    for _, grp in df.groupby("engine_id"):
        grp = grp.sort_values("cycle")
        vals = grp[sensors].to_numpy(dtype=np.float32)
        ruls = grp["RUL"].to_numpy(dtype=np.float32)
        for i in range(len(vals) - window_size + 1):
            X.append(vals[i : i + window_size])
            y.append(ruls[i + window_size - 1])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def create_test_last_windows(
    test_df: pd.DataFrame,
    window_size: int = 30,
    sensors: list[str] = USEFUL_SENSORS,
) -> np.ndarray:
    """Take the final window_size cycles of each test engine (pad beginning if shorter)."""
    X_test = []
    for _, grp in test_df.groupby("engine_id"):
        vals = grp.sort_values("cycle")[sensors].to_numpy(dtype=np.float32)
        if len(vals) < window_size:
            pad = np.repeat(vals[:1], window_size - len(vals), axis=0)
            vals = np.vstack([pad, vals])
        X_test.append(vals[-window_size:])
    return np.asarray(X_test, dtype=np.float32)
