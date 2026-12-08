"""Evaluation metrics and diagnostic plots for FD001 LSTM RUL predictions."""

from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold

from ml.common.labels import USEFUL_SENSORS, load_fd001
from ml.common.windowing import create_engine_windows, create_test_last_windows
from ml.lstm.model import RUL_LSTM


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


def recompute_bundle_metrics(
    artifact_dir: str | Path = "artifacts/lstm",
    data_dir: str = "data",
) -> dict:
    """Recompute authentic OOF validation and test metrics directly from saved fold checkpoints."""
    art = Path(artifact_dir)
    config = json.loads((art / "config.json").read_text(encoding="utf-8"))
    n_folds = int(config.get("n_folds", 1))
    w = int(config["window_size"])
    rul_cap = int(config["rul_cap"])
    seed = int(config.get("seed", 42))
    feat_cols = config.get("feature_cols", USEFUL_SENSORS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, test_df, rul_test = load_fd001(data_dir=data_dir, rul_cap=rul_cap)
    y_test = rul_test["RUL"].to_numpy(dtype=np.float32)
    engine_ids = np.sort(train_df["engine_id"].unique())

    if n_folds == 1:
        folds = [(engine_ids[engine_ids <= 80], engine_ids[engine_ids > 80])]
    else:
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        folds = [(engine_ids[tr_idx], engine_ids[va_idx]) for tr_idx, va_idx in kf.split(engine_ids)]

    all_y_val, all_val_pred, all_y_val_final, all_val_final_pred, fold_test_preds = [], [], [], [], []
    for f_idx, (_, va_ids) in enumerate(folds):
        va_df = train_df[train_df["engine_id"].isin(va_ids)].copy()
        # Evaluation truth is uncapped even when training and early stopping
        # used the piecewise-linear cap. These are complete train trajectories.
        va_last = va_df.groupby("engine_id")["cycle"].transform("max")
        va_df["RUL"] = va_last - va_df["cycle"]
        norm_file = art / (f"fold_{f_idx}_normalizer.joblib" if n_folds > 1 else "normalizer.joblib")
        ckpt_file = art / (f"fold_{f_idx}_lstm.pt" if n_folds > 1 else "best_lstm.pt")

        norm = joblib.load(norm_file)
        va_norm = norm.transform(va_df, sensors=USEFUL_SENSORS)
        te_norm = norm.transform(test_df, sensors=USEFUL_SENSORS)

        X_va, y_va = create_engine_windows(va_norm, window_size=w, sensors=feat_cols)
        X_te = create_test_last_windows(te_norm, window_size=w, sensors=feat_cols)

        model = RUL_LSTM(
            n_features=config["n_features"],
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
            bidirectional=config.get("bidirectional", True),
            use_conv=config.get("use_conv", True),
        ).to(device)
        model.load_state_dict(torch.load(ckpt_file, map_location=device, weights_only=True))
        model.eval()

        with torch.no_grad():
            va_p = []
            for i in range(0, len(X_va), 256):
                xb = torch.tensor(X_va[i : i + 256], dtype=torch.float32, device=device)
                va_p.append(model(xb).cpu().numpy())
            val_pred = np.clip(np.concatenate(va_p, axis=0), 0.0, float(rul_cap))
            te_xb = torch.tensor(X_te, dtype=torch.float32, device=device)
            test_pred = np.clip(model(te_xb).cpu().numpy(), 0.0, float(rul_cap))

        all_y_val.append(y_va)
        all_val_pred.append(val_pred)
        cursor = 0
        for _, engine_rows in va_df.groupby("engine_id", sort=True):
            n_windows = max(0, len(engine_rows) - w + 1)
            if n_windows:
                final_idx = cursor + n_windows - 1
                all_y_val_final.append(y_va[final_idx])
                all_val_final_pred.append(val_pred[final_idx])
            cursor += n_windows
        fold_test_preds.append(test_pred)

    val_metrics = compute_metrics(np.concatenate(all_y_val), np.concatenate(all_val_pred))
    final_val_metrics = compute_metrics(np.asarray(all_y_val_final), np.asarray(all_val_final_pred))
    ens_test_pred = np.clip(np.mean(fold_test_preds, axis=0), 0.0, float(rul_cap))
    test_metrics = compute_metrics(y_test, ens_test_pred)

    payload = {
        "selection_rule": "uncapped OOF validation RMSE and NASA score; official test metrics are final-cycle only and excluded from model selection",
        "validation_ground_truth": "uncapped real_RUL = per-engine max(cycle) - cycle",
        "prediction_clipping": f"predictions clipped to [0, {rul_cap}] before metric calculation",
        "val_all_cycles_uncapped": val_metrics,
        "val_final_cycle_per_engine_uncapped": final_val_metrics,
        "val": val_metrics,
        "test": test_metrics,
    }
    (art / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
