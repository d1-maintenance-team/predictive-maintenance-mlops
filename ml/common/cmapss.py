"""Validated, model-agnostic ingestion and target helpers for C-MAPSS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = ["engine_id", "cycle", "setting1", "setting2", "setting3"] + [
    f"s{i}" for i in range(1, 22)
]
NUMERIC_COLUMNS = RAW_COLUMNS


def validate_cmapss(data: pd.DataFrame, *, require_contiguous_cycles: bool = True) -> pd.DataFrame:
    """Validate FD001 row schema, values, engine IDs, and cycle sequences.

    Returns a sorted copy. FD001 trajectories start at cycle 1 and have one
    observation per cycle; gaps and duplicate cycles are rejected explicitly.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("C-MAPSS data must be a pandas DataFrame")
    if data.columns.tolist() != RAW_COLUMNS:
        raise ValueError(
            f"Expected columns in FD001 order ({len(RAW_COLUMNS)}): {RAW_COLUMNS}; "
            f"got {data.columns.tolist()}"
        )
    if data.empty:
        raise ValueError("C-MAPSS data must contain at least one row")
    out = data.copy()
    for column in NUMERIC_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    if out[NUMERIC_COLUMNS].isna().any().any():
        bad = out[NUMERIC_COLUMNS].columns[out[NUMERIC_COLUMNS].isna().any()].tolist()
        raise ValueError(f"Missing or non-numeric values in columns: {bad}")
    values = out[NUMERIC_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("FD001 values must all be finite")
    for key in ("engine_id", "cycle"):
        vals = out[key].to_numpy(dtype=np.float64)
        if (vals <= 0).any() or not np.equal(vals, np.floor(vals)).all():
            raise ValueError(f"{key} must contain positive integers")
        out[key] = vals.astype(np.int64)
    out = out.sort_values(["engine_id", "cycle"], kind="stable").reset_index(drop=True)
    duplicate = out.duplicated(["engine_id", "cycle"], keep=False)
    if duplicate.any():
        pairs = out.loc[duplicate, ["engine_id", "cycle"]].drop_duplicates().head(5)
        raise ValueError(f"Duplicate engine/cycle observations: {pairs.to_dict('records')}")
    if require_contiguous_cycles:
        for engine_id, group in out.groupby("engine_id", sort=False):
            cycles = group["cycle"].to_numpy()
            expected = np.arange(1, cycles[-1] + 1)
            if not np.array_equal(cycles, expected):
                missing = np.setdiff1d(expected, cycles)
                raise ValueError(
                    f"Engine {engine_id} has missing/non-contiguous cycles; "
                    f"first missing cycles: {missing[:5].tolist()}"
                )
    return out


def load_cmapss(path: str | Path) -> pd.DataFrame:
    """Load and validate a whitespace-separated 26-column C-MAPSS file."""
    path = Path(path)
    try:
        frame = pd.read_csv(path, sep=r"\s+", header=None, dtype=str)
    except Exception as exc:
        raise ValueError(f"Could not parse C-MAPSS file {path}: {exc}") from exc
    if frame.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"Expected 26 columns in {path}, got {frame.shape[1]}")
    frame.columns = RAW_COLUMNS
    return validate_cmapss(frame)


def add_rul_labels(data: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """Label complete run-to-failure training trajectories with remaining cycles.

    ``cap=None`` preserves uncapped RUL; a positive integer applies the common
    capped target ``min(RUL, cap)``. Apply only to complete training trajectories.
    """
    if cap is not None and (not isinstance(cap, (int, np.integer)) or cap < 1):
        raise ValueError("cap must be None or a positive integer")
    required = {"engine_id", "cycle"}
    if not required.issubset(data.columns):
        raise ValueError(f"Data must contain {sorted(required)}")
    if data.empty:
        raise ValueError("Cannot label empty data")
    out = data.sort_values(["engine_id", "cycle"], kind="stable").copy()
    last_cycle = out.groupby("engine_id", sort=False)["cycle"].transform("max")
    rul = last_cycle - out["cycle"]
    out["RUL"] = rul if cap is None else rul.clip(upper=cap)
    return out
