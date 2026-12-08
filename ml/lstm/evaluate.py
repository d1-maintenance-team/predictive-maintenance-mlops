"""Evaluation metrics and diagnostic plots for FD001 LSTM RUL predictions."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def nasa_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA PHM08 asymmetric score: penalizes late/overestimated RUL harder than early predictions."""
    diff = y_pred - y_true
    scores = np.where(diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(scores))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, NASA asymmetric score, and overestimation rate."""
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    nasa = nasa_asymmetric_score(y_true, y_pred)
    over_rate = float(np.mean(y_pred > y_true) * 100.0)
    return {
        "rmse": rmse,
        "mae": mae,
        "nasa_score": nasa,
        "overestimation_pct": over_rate,
    }


def save_evaluation_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_dir: str | Path = "artifacts/lstm",
) -> tuple[Path, Path]:
    """Generate Predicted-vs-True and Error-Distribution plots."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Sorted Engines + Scatter plot
    order = np.argsort(y_true)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(y_true[order], label="True RUL", color="#1a365d", linewidth=2)
    axes[0].plot(y_pred[order], label="Predicted RUL (LSTM)", color="#e53e3e", alpha=0.8)
    axes[0].set_title("FD001 Test Engines (Sorted by True RUL)")
    axes[0].set_xlabel("Test Engine Index (Sorted)")
    axes[0].set_ylabel("RUL (cycles)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(y_true, y_pred, alpha=0.7, color="#2b6cb0", edgecolors="white", s=35)
    lim = max(float(y_true.max()), float(y_pred.max()), 130.0)
    axes[1].plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Perfect Prediction")
    axes[1].set_title("Predicted vs True RUL (FD001 Test)")
    axes[1].set_xlabel("True RUL (cycles)")
    axes[1].set_ylabel("Predicted RUL (cycles)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    p1 = out_path / "pred_vs_true.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 2. Error histogram (pred - true)
    errors = y_pred - y_true
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(errors, bins=25, color="#3182ce", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("Prediction Error Distribution (Pred - True)")
    ax.set_xlabel("Error in Cycles  (<0 = Safe Early  |  >0 = Unsafe Late)")
    ax.set_ylabel("Number of Engines")
    ax.grid(alpha=0.3)

    p2 = out_path / "error_distribution.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    return p1, p2
