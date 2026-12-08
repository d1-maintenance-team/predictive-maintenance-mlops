"""Reproducible engine-level development splits with persisted assignments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


def split_engine_ids(
    engine_ids,
    *,
    validation_fraction: float = 0.2,
    random_state: int = 42,
    split_path: str | Path | None = None,
) -> tuple[list[int], list[int]]:
    """Split unique engine IDs and optionally persist the exact assignments.

    If a split file already exists, it is loaded and checked against the supplied
    engine universe instead of silently creating a different experiment split.
    """
    ids = np.asarray(sorted(set(int(x) for x in engine_ids)), dtype=np.int64)
    if len(ids) < 2:
        raise ValueError("At least two distinct engines are required")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    path = Path(split_path) if split_path is not None else None
    if path is not None and path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        train_ids = [int(x) for x in payload["train_engine_ids"]]
        val_ids = [int(x) for x in payload["validation_engine_ids"]]
        if set(train_ids) & set(val_ids) or set(train_ids + val_ids) != set(ids.tolist()):
            raise ValueError("Persisted split does not match the supplied engine IDs")
        return train_ids, val_ids
    train, val = train_test_split(
        ids,
        test_size=validation_fraction,
        random_state=random_state,
        shuffle=True,
    )
    train_ids, val_ids = sorted(train.tolist()), sorted(val.tolist())
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": "NASA C-MAPSS FD001",
            "random_state": random_state,
            "validation_fraction": validation_fraction,
            "train_engine_ids": train_ids,
            "validation_engine_ids": val_ids,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return train_ids, val_ids
