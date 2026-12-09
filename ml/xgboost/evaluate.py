"""Evaluate saved XGBoost test predictions against official FD001 RUL labels."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .train import regression_metrics

ROOT = Path(__file__).resolve().parents[2]


def evaluate(predictions_path=None, truth_path=None, *, clip_policy: str = "predicted_rul") -> dict:
    predictions_path = Path(predictions_path or ROOT / "models" / "xgboost" / "final_test_predictions.csv")
    truth_path = Path(truth_path or ROOT / "data" / "RUL_FD001.txt")
    pred_df = pd.read_csv(predictions_path)
    if "engine_id" in pred_df.columns:
        pred_df = pred_df.sort_values("engine_id").reset_index(drop=True)
        expected_ids = np.arange(1, len(pred_df) + 1)
        if not np.array_equal(pred_df["engine_id"].to_numpy(dtype=int), expected_ids):
            raise ValueError("Prediction engine IDs do not match canonical 1..N official FD001 ordering")
    truth = np.loadtxt(truth_path, dtype=np.float64).reshape(-1)
    col = clip_policy if clip_policy in pred_df.columns else "predicted_rul"
    pred = pred_df[col].to_numpy(dtype=np.float64)
    if len(pred) != len(truth):
        raise ValueError(f"Prediction count ({len(pred)}) != truth count ({len(truth)})")
    return regression_metrics(truth, np.maximum(pred, 0.0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default=str(ROOT / "models" / "xgboost" / "final_test_predictions.csv"))
    parser.add_argument("--truth", default=str(ROOT / "data" / "RUL_FD001.txt"))
    args = parser.parse_args()
    print("Official FD001 test metrics:", evaluate(args.predictions, args.truth))
