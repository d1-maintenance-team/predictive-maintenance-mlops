"""Efficient training pipeline for FD001 RUL (Conv1D-BiLSTM-Attention) with K-Fold Engine CV & MLflow."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold

from ml.common.labels import USEFUL_SENSORS, load_fd001
from ml.common.preprocessing import RegimeNormalizer
from ml.common.windowing import create_engine_windows, create_test_last_windows
from ml.lstm.dataset import SequenceRULDataset
from ml.lstm.evaluate import compute_metrics, save_evaluation_plots
from ml.lstm.model import RUL_LSTM


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict_batches(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i : i + batch_size], dtype=torch.float32, device=device)
            preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds, axis=0)


class AsymmetricMSELoss(nn.Module):
    """MSE loss that penalizes unsafe RUL overestimation slightly harder than early predictions."""

    def __init__(self, over_weight: float = 1.25):
        super().__init__()
        self.over_weight = over_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        weights = torch.where(diff > 0, self.over_weight, 1.0)
        return torch.mean(weights * (diff ** 2))


def train_single_fold(
    tr_df,
    va_df,
    test_df,
    args: argparse.Namespace,
    device: torch.device,
    ckpt_path: Path,
    norm_path: Path,
    fold_idx: int,
):
    dual_spans = tuple(int(s) for s in args.dual_ema.split(",")) if args.dual_ema else None
    normalizer = RegimeNormalizer(
        n_regimes=1,
        ema_span=args.ema_span,
        scaler_type=args.scaler,
        dual_ema_spans=dual_spans,
    )
    tr_norm = normalizer.fit_transform(tr_df, sensors=USEFUL_SENSORS)
    va_norm = normalizer.transform(va_df, sensors=USEFUL_SENSORS)
    te_norm = normalizer.transform(test_df, sensors=USEFUL_SENSORS)
    feat_cols = normalizer.get_feature_columns(USEFUL_SENSORS)

    X_tr, y_tr = create_engine_windows(tr_norm, window_size=args.window_size, sensors=feat_cols)
    X_va, y_va = create_engine_windows(va_norm, window_size=args.window_size, sensors=feat_cols)
    X_te = create_test_last_windows(te_norm, window_size=args.window_size, sensors=feat_cols)

    loader = DataLoader(SequenceRULDataset(X_tr, y_tr), batch_size=args.batch_size, shuffle=True)

    model = RUL_LSTM(
        n_features=len(feat_cols),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
        use_conv=args.use_conv,
    ).to(device)

    criterion = AsymmetricMSELoss(over_weight=args.over_weight) if args.over_weight > 1.0 else nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_val_rmse = float("inf")
    wait = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_sq_err = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                total_sq_err += float(torch.sum((torch.clamp(preds, 0.0, float(args.rul_cap)) - yb) ** 2).item())

        train_rmse = float(np.sqrt(total_sq_err / len(X_tr)))
        val_pred = np.clip(predict_batches(model, X_va, device), 0.0, float(args.rul_cap))
        val_rmse = float(np.sqrt(np.mean((val_pred - y_va) ** 2)))
        scheduler.step()

        if epoch == 1 or val_rmse < best_val_rmse or epoch % 5 == 0:
            print(
                f"[Fold {fold_idx}] Epoch {epoch:02d}/{args.epochs} | Train RMSE: {train_rmse:5.2f} | Val RMSE: {val_rmse:5.2f}"
            )

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            wait = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"[Fold {fold_idx}] Early stop at epoch {epoch} (Best Val RMSE: {best_val_rmse:.2f})")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    joblib.dump(normalizer, norm_path)

    val_pred = np.clip(predict_batches(model, X_va, device), 0.0, float(args.rul_cap))
    test_pred = np.clip(predict_batches(model, X_te, device), 0.0, float(args.rul_cap))
    return model, X_va[:1], y_va, val_pred, test_pred, best_val_rmse


def log_to_mlflow(
    config: dict,
    val_metrics: dict[str, float],
    test_metrics: dict[str, float],
    artifact_dir: Path,
    rep_model: nn.Module,
    input_example: np.ndarray,
    tracking_uri: str,
) -> None:
    try:
        import mlflow
        import mlflow.pytorch

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("D1-FD001-RUL")
        run_name = f"conv_bilstm_k{config['n_folds']}_h{config['hidden_size']}_w{config['window_size']}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(config)
            mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
            for fname in ["config.json", "pred_vs_true.png", "error_distribution.png"]:
                fpath = artifact_dir / fname
                if fpath.exists():
                    mlflow.log_artifact(str(fpath))
            model_cpu = rep_model.to("cpu").eval()
            mlflow.pytorch.log_model(
                model_cpu,
                name="model",
                input_example=input_example,
                registered_model_name="fd001_rul_lstm",
            )
        print(f"[MLflow] Logged and registered run '{run_name}' to {tracking_uri}")
    except Exception as exc:
        print(f"[MLflow] Skipped logging ({exc})")


def train_lstm(args: argparse.Namespace) -> dict[str, float]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Conv1D-BiLSTM-Attention on device: {device} | n_folds={args.n_folds}")

    train_df, test_df, rul_test = load_fd001(data_dir=args.data_dir, rul_cap=args.rul_cap)
    y_test = rul_test["RUL"].to_numpy(dtype=np.float32)

    art_dir = Path(args.artifact_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    engine_ids = np.sort(train_df["engine_id"].unique())
    if args.n_folds == 1:
        folds = [(engine_ids[engine_ids <= 80], engine_ids[engine_ids > 80])]
    else:
        kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
        folds = [(engine_ids[tr_idx], engine_ids[va_idx]) for tr_idx, va_idx in kf.split(engine_ids)]

    all_y_val, all_val_pred, fold_test_preds = [], [], []
    best_single_rmse = float("inf")
    rep_model, rep_example = None, None

    for f_idx, (tr_ids, va_ids) in enumerate(folds):
        set_seed(args.seed + f_idx)
        tr_df = train_df[train_df["engine_id"].isin(tr_ids)].copy()
        va_df = train_df[train_df["engine_id"].isin(va_ids)].copy()

        ckpt_path = art_dir / (f"fold_{f_idx}_lstm.pt" if args.n_folds > 1 else "best_lstm.pt")
        norm_path = art_dir / (f"fold_{f_idx}_normalizer.joblib" if args.n_folds > 1 else "normalizer.joblib")

        model, ex, y_va, val_pred, test_pred, val_rmse = train_single_fold(
            tr_df, va_df, test_df, args, device, ckpt_path, norm_path, f_idx
        )
        all_y_val.append(y_va)
        all_val_pred.append(val_pred)
        fold_test_preds.append(test_pred)

        if val_rmse < best_single_rmse:
            best_single_rmse = val_rmse
            rep_model, rep_example = model, ex
            if args.n_folds > 1:
                torch.save(model.state_dict(), art_dir / "best_lstm.pt")
                joblib.dump(joblib.load(norm_path), art_dir / "normalizer.joblib")

    oof_y = np.concatenate(all_y_val)
    oof_pred = np.concatenate(all_val_pred)
    ens_test_pred = np.clip(np.mean(fold_test_preds, axis=0), 0.0, float(args.rul_cap))

    val_metrics = compute_metrics(oof_y, oof_pred)
    test_metrics = compute_metrics(y_test, ens_test_pred)

    dual_spans = tuple(int(s) for s in args.dual_ema.split(",")) if args.dual_ema else None
    feat_cols = (
        [f"{s}_ema{span}" for span in dual_spans for s in USEFUL_SENSORS]
        if dual_spans
        else list(USEFUL_SENSORS)
    )
    config = {
        "model_type": "conv_bilstm_attn_v2",
        "n_features": len(feat_cols),
        "feature_cols": feat_cols,
        "window_size": args.window_size,
        "rul_cap": args.rul_cap,
        "scaler": args.scaler,
        "ema_span": args.ema_span,
        "dual_ema": args.dual_ema,
        "over_weight": args.over_weight,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "bidirectional": args.bidirectional,
        "use_conv": args.use_conv,
        "n_folds": args.n_folds,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
    }
    (art_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (art_dir / "metrics.json").write_text(
        json.dumps({"val": val_metrics, "test": test_metrics}, indent=2), encoding="utf-8"
    )
    save_evaluation_plots(y_test, ens_test_pred, out_dir=art_dir)

    print("\n=== FINAL FD001 EVALUATION (OOF VAL + ENSEMBLE TEST) ===")
    print(f"OOF Val -> RMSE: {val_metrics['rmse']:.2f} | MAE: {val_metrics['mae']:.2f}")
    print(
        f"Test    -> RMSE: {test_metrics['rmse']:.2f} | MAE: {test_metrics['mae']:.2f} "
        f"| NASA Score: {test_metrics['nasa_score']:.1f} | Overestimation: {test_metrics['overestimation_pct']:.1f}%"
    )
    print("Published FD001 Ref: Zheng et al. (IEEE 2017) LSTM = 16.14 RMSE | Li et al. (2018) CNN = 12.61 RMSE")

    if not args.no_mlflow and rep_model is not None and rep_example is not None:
        log_to_mlflow(config, val_metrics, test_metrics, art_dir, rep_model, rep_example, args.mlflow_uri)

    return {"val": val_metrics, "test": test_metrics}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Conv1D-BiLSTM-Attention on NASA C-MAPSS FD001")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--artifact-dir", default="artifacts/lstm")
    p.add_argument("--window-size", type=int, default=40)
    p.add_argument("--rul-cap", type=int, default=125)
    p.add_argument("--scaler", choices=["standard", "minmax"], default="minmax")
    p.add_argument("--ema-span", type=int, default=0)
    p.add_argument("--dual-ema", default="3,10,25")
    p.add_argument("--over-weight", type=float, default=1.25)
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--bidirectional", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-conv", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mlflow-uri", default="http://localhost:5000")
    p.add_argument("--no-mlflow", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_lstm(parse_args())
