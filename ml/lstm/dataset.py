"""PyTorch Dataset and data preparation for FD001 LSTM training."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from ml.common.labels import USEFUL_SENSORS, load_fd001
from ml.common.preprocessing import RegimeNormalizer
from ml.common.windowing import create_engine_windows, create_test_last_windows


class SequenceRULDataset(Dataset):
    """PyTorch Dataset wrapping (N, window_size, n_features) windows and RUL targets."""

    def __init__(self, X: np.ndarray, y: np.ndarray | None = None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


@dataclass
class FD001Splits:
    train_loader: DataLoader
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    normalizer: RegimeNormalizer


def prepare_fd001_splits(
    data_dir: str = "data",
    window_size: int = 30,
    rul_cap: int = 125,
    train_engine_cutoff: int = 80,
    batch_size: int = 64,
    n_regimes: int = 1,
    ema_span: int = 5,
    sensors: list[str] = USEFUL_SENSORS,
) -> FD001Splits:
    """Load FD001, split strictly by engine_id (80/20), fit normalizer on train only, build windows."""
    train_df, test_df, rul_test = load_fd001(data_dir=data_dir, rul_cap=rul_cap)

    tr_df = train_df[train_df["engine_id"] <= train_engine_cutoff].copy()
    va_df = train_df[train_df["engine_id"] > train_engine_cutoff].copy()

    normalizer = RegimeNormalizer(n_regimes=n_regimes, ema_span=ema_span)
    tr_df = normalizer.fit_transform(tr_df, sensors=sensors)
    va_df = normalizer.transform(va_df, sensors=sensors)
    te_df = normalizer.transform(test_df, sensors=sensors)

    X_train, y_train = create_engine_windows(tr_df, window_size=window_size, sensors=sensors)
    X_val, y_val = create_engine_windows(va_df, window_size=window_size, sensors=sensors)
    X_test = create_test_last_windows(te_df, window_size=window_size, sensors=sensors)
    y_test = rul_test["RUL"].to_numpy(dtype=np.float32)

    train_loader = DataLoader(
        SequenceRULDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )
    return FD001Splits(
        train_loader=train_loader,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        normalizer=normalizer,
    )
