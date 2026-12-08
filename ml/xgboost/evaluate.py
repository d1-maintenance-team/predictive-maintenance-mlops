"""Evaluate saved XGBoost test predictions against official FD001 RUL labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[2]

def evaluate(predictions_path=None, truth_path=None):
    predictions_path = Path(predictions_path or ROOT / "models" / "xgboost" / "test_predictions.csv")
    truth_path = Path(truth_path or ROOT / "data" / "RUL_FD001.txt")
    pred_df = pd.read_csv(predictions_path)
    truth = np.loadtxt(truth_path, dtype=np.float32).reshape(-1)
    pred = pred_df["predicted_rul"].to_numpy(dtype=np.float32)
    if len(pred) != len(truth):
        raise ValueError(f"Prediction count ({len(pred)}) != truth count ({len(truth)})")
    pred = np.maximum(pred, 0)
    return {
        "rmse": float(np.sqrt(mean_squared_error(truth, pred))),
        "mae": float(mean_absolute_error(truth, pred)),
    }

if __name__ == "__main__":
    print("Official FD001 test metrics:", evaluate())
