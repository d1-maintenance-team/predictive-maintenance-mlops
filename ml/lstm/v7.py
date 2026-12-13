"""GPU-accelerated LSTM v7 pipeline for NASA C-MAPSS FD001 (Workstream E).

Strictly train-only during protocol generation, Optuna search, and 5-fold outer CV.
Official test files (`test_FD001.txt`, `RUL_FD001.txt`) are read ONLY when
`--final --evaluate-official` is explicitly passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel

from ml.common.labels import USEFUL_SENSORS, load_fd001_train
from ml.lstm.model import RUL_LSTM
from ml.xgboost.study import build_truncation_indices
from ml.xgboost.train import engine_kfold_splits

ROOT = Path(__file__).resolve().parents[2]
ART_DIR = ROOT / "artifacts" / "lstm_v7"
DATA_DIR = ROOT / "data"
MAX_CYCLE_SCALE = 362.0

SEARCH_SPACE = {
    "window": [30, 40, 50],
    "conv": [True, False],
    "hidden": [64, 96, 128],
    "layers": [1, 2],
    "bidirectional": [True, False],
    "pooling": ["terminal", "attention"],
    "inputs": ["raw", "raw_ema10", "raw_delta_baseline"],
    "age_channel": [True, False],
    "dropout": [0.1, 0.35],
    "max_lr": [3e-4, 3e-3],
    "weight_decay": [1e-5, 1e-3],
    "noise_sigma": [0.0, 0.02, 0.05],
    "cap": [125, 130, 135],
    "oversample_high_rul": [True, False],
}

RUL_BANDS = [(0, 30), (30, 60), (60, 90), (90, 125), (125, 1000)]


def nasa_penalty(err: np.ndarray) -> np.ndarray:
    e = np.asarray(err, dtype=np.float64)
    return np.expm1(np.where(e > 0.0, e / 10.0, -e / 13.0))


def compute_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(y_pred, dtype=np.float64)
    true = np.asarray(y_true, dtype=np.float64)
    err = pred - true
    bands: dict[str, float | None] = {}
    for lo, hi in RUL_BANDS:
        mask = (true >= lo) & (true < hi)
        label = f"{lo}-{hi}" if hi < 1000 else f"{lo}+"
        bands[label] = round(float(np.sqrt(np.mean(err[mask] ** 2))), 4) if mask.any() else None
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "nasa_score_sum": float(np.sum(nasa_penalty(err))),
        "nasa_score_mean": float(np.mean(nasa_penalty(err))),
        "bias": float(np.mean(err)),
        "overestimation_pct": float(np.mean(pred > true) * 100.0),
        "band_rmse": bands,
    }


def compute_causal_features(df: pd.DataFrame, mode: str) -> np.ndarray:
    """Strictly causal feature extraction per engine (no future leakage)."""
    raw = df[USEFUL_SENSORS].astype(np.float32)
    if mode == "raw":
        return raw.to_numpy(dtype=np.float32)
    groups = raw.groupby(df["engine_id"], sort=False)
    if mode == "raw_ema10":
        ema10 = groups.ewm(span=10, adjust=False).mean().droplevel(0).reindex(raw.index)
        return np.concatenate([raw.to_numpy(dtype=np.float32), ema10.to_numpy(dtype=np.float32)], axis=1)
    if mode == "raw_delta_baseline":
        # Causal engine baseline: expanding mean for cycles 1..10, frozen at cycle 10 thereafter
        base_parts = []
        for _, grp in groups:
            exp = grp.expanding(min_periods=1).mean()
            if len(exp) > 10:
                exp.iloc[10:] = exp.iloc[9].to_numpy()
            base_parts.append(exp)
        baseline = pd.concat(base_parts, axis=0).reindex(raw.index)
        delta = raw - baseline
        return np.concatenate([raw.to_numpy(dtype=np.float32), delta.to_numpy(dtype=np.float32)], axis=1)
    raise ValueError(f"Unknown inputs mode: {mode}")


def build_masked_windows(
    scaled_x: np.ndarray,
    cycles: np.ndarray,
    row_indices: np.ndarray,
    window: int,
    age_channel: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-padded causal windows + mask channel (+ optional per-step normalized age)."""
    n_rows = scaled_x.shape[0]
    ends = np.asarray(row_indices, dtype=np.int64)
    end_cycles = cycles[ends]
    starts = ends - (end_cycles - 1)

    offsets = np.arange(1 - window, 1, dtype=np.int64)  # (W,)
    pos = ends[:, None] + offsets[None, :]              # (B, W)
    valid = pos >= starts[:, None]                      # (B, W)
    mask = valid.astype(np.float32)
    pos_safe = np.clip(pos, 0, n_rows - 1)

    xw = scaled_x[pos_safe] * mask[:, :, None]          # (B, W, F)
    chans = [xw]
    if age_channel:
        step_cyc = np.clip(end_cycles[:, None] + offsets[None, :], 0, 10000).astype(np.float32)
        age_seq = (step_cyc / MAX_CYCLE_SCALE) * mask
        chans.append(age_seq[:, :, None])
    chans.append(mask[:, :, None])
    x_out = np.concatenate(chans, axis=2).astype(np.float32)
    age_head = (end_cycles.astype(np.float32) / MAX_CYCLE_SCALE).astype(np.float32)
    return x_out, age_head


def create_v7_model(cfg: dict[str, Any], n_sensor_features: int) -> RUL_LSTM:
    in_features = n_sensor_features + 1 + (1 if cfg.get("age_channel", False) else 0)
    return RUL_LSTM(
        n_features=in_features,
        hidden_size=int(cfg["hidden"]),
        num_layers=int(cfg["layers"]),
        dropout=float(cfg["dropout"]),
        bidirectional=bool(cfg["bidirectional"]),
        use_conv=bool(cfg["conv"]),
        pooling=str(cfg["pooling"]),
        age=True,
    )


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit_fold(
    data: pd.DataFrame,
    raw_feat: np.ndarray,
    train_eids: np.ndarray,
    val_indices: np.ndarray | None,
    cfg: dict[str, Any],
    seed: int,
    max_epochs: int = 150,
    patience: int = 20,
    batch_size: int = 128,
    over_weight: float = 1.0,
    use_swa: bool = True,
    refit_epochs: int | None = None,
    trial_prune_cb=None,
) -> dict[str, Any]:
    """Train one fold on GPU (with AMP + OneCycleLR + optional SWA) and evaluate on val_indices."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = _device()
    use_amp = dev.type == "cuda"
    ids = data["engine_id"].to_numpy()
    cycles = data["cycle"].to_numpy(dtype=np.int64)
    truth = data["RUL_uncapped"].to_numpy(dtype=np.float32)

    train_mask = np.isin(ids, train_eids)
    train_all_rows = np.flatnonzero(train_mask)
    # Fit scaler strictly on training engines
    mean = raw_feat[train_all_rows].mean(axis=0).astype(np.float32)
    std = np.clip(raw_feat[train_all_rows].std(axis=0), 1e-6, None).astype(np.float32)
    scaled = ((raw_feat - mean) / std).astype(np.float32)

    # Training rows: cycle >= 10 (includes short prefixes 10..W with mask padding)
    train_rows = np.flatnonzero(train_mask & (cycles >= 10))
    cap = float(cfg["cap"])
    targets = np.clip(truth, 0.0, cap) / cap

    # Inverse engine-length weights (+ optional oversampling of RUL in [60, 130])
    counts = np.bincount(ids)
    row_w = (1.0 / np.maximum(counts[ids[train_rows]], 1)).astype(np.float64)
    if cfg.get("oversample_high_rul", False):
        high_mask = (truth[train_rows] >= 60.0) & (truth[train_rows] <= 130.0)
        row_w[high_mask] *= 2.0
    row_w /= row_w.sum()

    # Pre-build training and validation windows once (fast on GPU!)
    win = int(cfg["window"])
    age_ch = bool(cfg.get("age_channel", False))
    x_tr_np, a_tr_np = build_masked_windows(scaled, cycles, train_rows, win, age_ch)
    y_tr_np = targets[train_rows].astype(np.float32)

    x_tr = torch.from_numpy(x_tr_np).to(dev)
    a_tr = torch.from_numpy(a_tr_np).to(dev)
    y_tr = torch.from_numpy(y_tr_np).to(dev)

    if val_indices is not None and len(val_indices) > 0:
        x_va_np, a_va_np = build_masked_windows(scaled, cycles, val_indices, win, age_ch)
        x_va = torch.from_numpy(x_va_np).to(dev)
        a_va = torch.from_numpy(a_va_np).to(dev)
        y_va_true = truth[val_indices]
    else:
        x_va = a_va = y_va_true = None

    model = create_v7_model(cfg, raw_feat.shape[1]).to(dev)
    total_epochs = int(refit_epochs) if refit_epochs is not None else int(max_epochs)
    steps_per_epoch = max(1, math.ceil(len(train_rows) / batch_size))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["max_lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(cfg["max_lr"]),
        epochs=total_epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.2,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = np.random.default_rng(seed)
    noise_sigma = float(cfg.get("noise_sigma", 0.0))
    n_sensor = raw_feat.shape[1]

    best_rmse = float("inf")
    best_epoch = 1
    best_state = None
    best_pred = None
    no_improve = 0

    swa_model = AveragedModel(model) if use_swa else None
    swa_start = max(1, int(total_epochs * 0.75))
    swa_updates = 0

    for epoch in range(1, total_epochs + 1):
        model.train()
        # Sample weighted indices each epoch
        sampled = rng.choice(len(train_rows), size=steps_per_epoch * batch_size, replace=True, p=row_w)
        sampled_t = torch.from_numpy(sampled).to(dev)
        for s in range(steps_per_epoch):
            b_idx = sampled_t[s * batch_size : (s + 1) * batch_size]
            xb = x_tr[b_idx]
            ab = a_tr[b_idx]
            yb = y_tr[b_idx]
            if noise_sigma > 0.0:
                xb = xb.clone()
                mask_b = xb[:, :, -1:]
                xb[:, :, :n_sensor] = xb[:, :, :n_sensor] + torch.randn_like(xb[:, :, :n_sensor]) * noise_sigma * mask_b

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_b = model(xb, ab)
                err = pred_b - yb
                if over_weight != 1.0:
                    w = torch.where(err > 0.0, over_weight, 1.0)
                    loss = (err.square() * w).mean()
                else:
                    loss = err.square().mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()

        if swa_model is not None and epoch >= swa_start:
            swa_model.update_parameters(model)
            swa_updates += 1

        if x_va is None:
            continue

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            p_va = (model(x_va, a_va).float().cpu().numpy() * cap).clip(0.0, cap)
        rmse = float(np.sqrt(np.mean((p_va - y_va_true) ** 2)))
        if rmse < best_rmse - 1e-4:
            best_rmse = rmse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_pred = p_va
            no_improve = 0
        else:
            no_improve += 1

        if trial_prune_cb is not None:
            trial_prune_cb(epoch, rmse)

        if refit_epochs is None and no_improve >= patience:
            break

    # Evaluate SWA model if it accumulated updates; keep SWA if better on val (or always on refit)
    final_state = best_state if best_state is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if swa_model is not None and swa_updates >= 2:
        swa_state = {k: v.detach().cpu().clone() for k, v in swa_model.module.state_dict().items()}
        if x_va is not None:
            swa_model.module.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                p_swa = (swa_model.module(x_va, a_va).float().cpu().numpy() * cap).clip(0.0, cap)
            rmse_swa = float(np.sqrt(np.mean((p_swa - y_va_true) ** 2)))
            if rmse_swa < best_rmse:
                best_rmse = rmse_swa
                best_pred = p_swa
                final_state = swa_state
        else:
            final_state = swa_state

    return {
        "best_rmse": best_rmse,
        "best_epoch": best_epoch,
        "pred": best_pred,
        "state_dict": final_state,
        "mean": mean,
        "std": std,
        "seconds": time.perf_counter() - t0,
    }


def predict_indices_tta(
    model: nn.Module,
    scaled_x: np.ndarray,
    cycles: np.ndarray,
    indices: np.ndarray,
    cfg: dict[str, Any],
    k_max: int = 0,
    batch_size: int = 512,
) -> np.ndarray:
    """Causal test-time averaging: average pred(t-k) - k for k=0..k_max when history >= window + k_max."""
    dev = _device()
    model = model.to(dev).eval()
    win = int(cfg["window"])
    age_ch = bool(cfg.get("age_channel", False))
    cap = float(cfg["cap"])

    def _run_batch(idx_arr: np.ndarray) -> np.ndarray:
        outs = []
        for i in range(0, len(idx_arr), batch_size):
            b = idx_arr[i : i + batch_size]
            xb, ab = build_masked_windows(scaled_x, cycles, b, win, age_ch)
            with torch.no_grad():
                p = model(torch.from_numpy(xb).to(dev), torch.from_numpy(ab).to(dev)).float().cpu().numpy() * cap
            outs.append(p)
        return np.concatenate(outs, axis=0)

    idx_arr = np.asarray(indices, dtype=np.int64)
    base_pred = _run_batch(idx_arr)
    if k_max <= 0:
        return np.clip(base_pred, 0.0, cap)

    acc = base_pred.copy()
    cnt = np.ones_like(acc)
    elig = cycles[idx_arr] >= (win + k_max)
    elig_pos = np.flatnonzero(elig)
    if len(elig_pos) > 0:
        for k in range(1, k_max + 1):
            shifted_pred = _run_batch(idx_arr[elig_pos] - k) - float(k)
            acc[elig_pos] += shifted_pred
            cnt[elig_pos] += 1.0
    return np.clip(acc / cnt, 0.0, cap)


def write_protocol() -> dict[str, Any]:
    """E2: Lock and save artifacts/lstm_v7/protocol.json BEFORE any training."""
    ART_DIR.mkdir(parents=True, exist_ok=True)
    data = load_fd001_train(str(DATA_DIR)).sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    ids = data["engine_id"].unique()
    outer_folds = engine_kfold_splits(ids, 5)
    inner_fold0 = engine_kfold_splits(outer_folds[0][0], 3)
    cuts = build_truncation_indices(data)

    split_path = DATA_DIR / "splits" / "fd001_seed42.json"
    protocol = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_file": "data/train_FD001.txt",
        "train_sha256": hashlib.sha256((DATA_DIR / "train_FD001.txt").read_bytes()).hexdigest(),
        "split_file_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest() if split_path.exists() else None,
        "outer_cv": {
            "n_splits": 5,
            "seed": 42,
            "val_engine_ids": [v.tolist() for _, v in outer_folds],
        },
        "inner_cv_fold0": {
            "n_splits": 3,
            "seed": 42,
            "val_engine_ids": [v.tolist() for _, v in inner_fold0],
        },
        "evaluation_cuts": {
            "name": "active_multi",
            "n_cuts_total": int(len(cuts["active_multi"])),
            "indices": cuts["active_multi"].tolist(),
        },
        "seeds": [42, 73, 101, 202],
        "search_space": SEARCH_SPACE,
        "decision_rule": "Lowest 5-fold outer-CV RMSE against uncapped active_multi truth wins. Within 0.1 RMSE, prefer simpler model (fewer parameters), then lower NASA score.",
        "official_test_policy": "Official test files are never read during protocol, Optuna search, or CV; read once in --final --evaluate-official.",
    }
    out_path = ART_DIR / "protocol.json"
    out_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"[E2] Wrote locked protocol -> {out_path}")
    return protocol


def _log_mlflow_trial(trial_num: int, cfg: dict[str, Any], metrics: dict[str, Any], seconds: float) -> None:
    if os.getenv("SKIP_MLFLOW", "0") == "1":
        return
    try:
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
        import mlflow

        uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("D1-FD001-LSTM-v7")
        with mlflow.start_run(run_name=f"optuna-trial-{trial_num:03d}"):
            mlflow.log_params({k: str(v) for k, v in cfg.items()})
            mlflow.log_metrics({
                "inner_cv_rmse": metrics["rmse"],
                "inner_cv_mae": metrics["mae"],
                "inner_cv_nasa_mean": metrics["nasa_score_mean"],
                "inner_cv_bias": metrics["bias"],
                "train_seconds": seconds,
            })
    except Exception as exc:
        print(f"[MLflow] skipped trial {trial_num}: {exc}", flush=True)


def run_optuna_study(n_trials: int, max_epochs: int, patience: int, db_name: str = "optuna.db", smoke: bool = False) -> None:
    import optuna

    ART_DIR.mkdir(parents=True, exist_ok=True)
    proto_path = ART_DIR / "protocol.json"
    if not proto_path.exists():
        raise FileNotFoundError("Run --write-protocol and commit protocol.json before training (E2).")
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))

    data = load_fd001_train(str(DATA_DIR)).sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    feats = {m: compute_causal_features(data, m) for m in SEARCH_SPACE["inputs"]}
    active = np.asarray(protocol["evaluation_cuts"]["indices"], dtype=np.int64)
    outer0_val = set(protocol["outer_cv"]["val_engine_ids"][0])
    outer0_pool = np.array([e for e in data["engine_id"].unique() if e not in outer0_val])
    inner_val_sets = [np.array(v) for v in protocol["inner_cv_fold0"]["val_engine_ids"]]
    inner_folds = []
    for v_eids in inner_val_sets:
        tr_eids = np.array([e for e in outer0_pool if e not in set(v_eids)])
        val_idx = active[data["engine_id"].iloc[active].isin(v_eids).to_numpy()]
        inner_folds.append((tr_eids, val_idx))
    if smoke:
        inner_folds = inner_folds[:1]

    storage = f"sqlite:///{(ART_DIR / db_name).as_posix()}"
    study = optuna.create_study(
        study_name="lstm_v7_fd001",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=15),
    )

    def objective(trial: optuna.Trial) -> float:
        cfg = {
            "window": trial.suggest_categorical("window", SEARCH_SPACE["window"]),
            "conv": trial.suggest_categorical("conv", SEARCH_SPACE["conv"]),
            "hidden": trial.suggest_categorical("hidden", SEARCH_SPACE["hidden"]),
            "layers": trial.suggest_categorical("layers", SEARCH_SPACE["layers"]),
            "bidirectional": trial.suggest_categorical("bidirectional", SEARCH_SPACE["bidirectional"]),
            "pooling": trial.suggest_categorical("pooling", SEARCH_SPACE["pooling"]),
            "inputs": trial.suggest_categorical("inputs", SEARCH_SPACE["inputs"]),
            "age_channel": trial.suggest_categorical("age_channel", SEARCH_SPACE["age_channel"]),
            "dropout": round(trial.suggest_float("dropout", 0.1, 0.35), 4),
            "max_lr": float(trial.suggest_float("max_lr", 3e-4, 3e-3, log=True)),
            "weight_decay": float(trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)),
            "noise_sigma": trial.suggest_categorical("noise_sigma", SEARCH_SPACE["noise_sigma"]),
            "cap": trial.suggest_categorical("cap", SEARCH_SPACE["cap"]),
            "oversample_high_rul": trial.suggest_categorical("oversample_high_rul", SEARCH_SPACE["oversample_high_rul"]),
        }
        preds, trues, secs, best_epochs = [], [], 0.0, []
        for f_idx, (tr_eids, val_idx) in enumerate(inner_folds):
            def _prune(ep: int, val_rmse: float) -> None:
                if f_idx == 0:
                    trial.report(val_rmse, step=ep)
                    if trial.should_prune():
                        raise optuna.TrialPruned()

            res = fit_fold(
                data,
                feats[cfg["inputs"]],
                tr_eids,
                val_idx,
                cfg,
                seed=42 + f_idx,
                max_epochs=max_epochs,
                patience=patience,
                use_swa=not smoke,
                trial_prune_cb=_prune if not smoke else None,
            )
            preds.append(res["pred"])
            trues.append(data["RUL_uncapped"].to_numpy()[val_idx])
            secs += res["seconds"]
            best_epochs.append(res["best_epoch"])

        all_pred = np.concatenate(preds)
        all_true = np.concatenate(trues)
        m = compute_metrics(all_pred, all_true)
        trial.set_user_attr("best_epoch_median", int(np.median(best_epochs)))
        trial.set_user_attr("nasa_mean", m["nasa_score_mean"])
        trial.set_user_attr("bias", m["bias"])
        print(
            f"[Trial {trial.number:03d}] inner_rmse={m['rmse']:.4f} nasa={m['nasa_score_mean']:.3f} "
            f"bias={m['bias']:+.2f} ep={int(np.median(best_epochs))} ({secs:.1f}s) cfg={cfg['inputs']}/W{cfg['window']}/H{cfg['hidden']}/cap{cfg['cap']}",
            flush=True,
        )
        if not smoke:
            _log_mlflow_trial(trial.number, cfg, m, secs)
        return m["rmse"]

    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, n_trials - completed)
    print(f"[Optuna] device={_device()} completed={completed} target={n_trials} remaining={remaining}", flush=True)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    print(f"[Optuna] DONE best_rmse={study.best_value:.4f} best_params={study.best_params}", flush=True)


def revalidate_top3(max_epochs: int = 150, patience: int = 20) -> dict[str, Any]:
    """E4: Re-validate top 3 Optuna configs on all 5 outer folds."""
    import optuna

    protocol = json.loads((ART_DIR / "protocol.json").read_text(encoding="utf-8"))
    storage = f"sqlite:///{(ART_DIR / 'optuna.db').as_posix()}"
    study = optuna.load_study(study_name="lstm_v7_fd001", storage=storage)
    complete = sorted(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
        key=lambda t: t.value,
    )
    top3_cfgs = []
    seen = set()
    for t in complete:
        key = json.dumps(t.params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            top3_cfgs.append((t.number, t.value, dict(t.params)))
        if len(top3_cfgs) >= 3:
            break

    data = load_fd001_train(str(DATA_DIR)).sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    active = np.asarray(protocol["evaluation_cuts"]["indices"], dtype=np.int64)
    all_eids = data["engine_id"].unique()
    outer_val_sets = [np.array(v) for v in protocol["outer_cv"]["val_engine_ids"]]
    feats = {m: compute_causal_features(data, m) for m in {c["inputs"] for _, _, c in top3_cfgs}}

    rows = []
    for rank, (tnum, inner_rmse, cfg) in enumerate(top3_cfgs, start=1):
        oof_preds, oof_trues, ep_list = [], [], []
        for f_idx, v_eids in enumerate(outer_val_sets):
            tr_eids = np.array([e for e in all_eids if e not in set(v_eids)])
            val_idx = active[data["engine_id"].iloc[active].isin(v_eids).to_numpy()]
            res = fit_fold(
                data, feats[cfg["inputs"]], tr_eids, val_idx, cfg,
                seed=42 + f_idx, max_epochs=max_epochs, patience=patience, use_swa=True,
            )
            oof_preds.append(res["pred"])
            oof_trues.append(data["RUL_uncapped"].to_numpy()[val_idx])
            ep_list.append(res["best_epoch"])
        m = compute_metrics(np.concatenate(oof_preds), np.concatenate(oof_trues))
        n_params = sum(p.numel() for p in create_v7_model(cfg, feats[cfg["inputs"]].shape[1]).parameters())
        rec = {
            "rank_inner": rank,
            "trial_number": tnum,
            "inner_rmse": float(inner_rmse),
            "outer_cv_rmse": m["rmse"],
            "outer_cv_mae": m["mae"],
            "outer_cv_nasa_mean": m["nasa_score_mean"],
            "outer_cv_bias": m["bias"],
            "median_best_epoch": int(np.median(ep_list)),
            "n_params": int(n_params),
            "band_rmse": m["band_rmse"],
            "config": cfg,
        }
        rows.append(rec)
        print(f"[Top3 #{rank} trial={tnum}] outer_rmse={m['rmse']:.4f} nasa={m['nasa_score_mean']:.3f} params={n_params}", flush=True)

    # E2 Decision rule: lowest outer-CV RMSE; within 0.1 prefer simpler (fewer params), then lower NASA
    best_rmse = min(r["outer_cv_rmse"] for r in rows)
    near = [r for r in rows if r["outer_cv_rmse"] <= best_rmse + 0.1]
    winner = min(near, key=lambda r: (r["n_params"], r["outer_cv_nasa_mean"]))
    summary = {"candidates": rows, "winner": winner}
    (ART_DIR / "top3.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame([
        {k: v for k, v in r.items() if k not in ("config", "band_rmse")} for r in rows
    ]).to_csv(ART_DIR / "cv_results.csv", index=False)
    print(f"[E4] Locked winner: trial={winner['trial_number']} outer_cv_rmse={winner['outer_cv_rmse']:.4f}", flush=True)
    return summary


def run_final_and_official(evaluate_official: bool = False) -> dict[str, Any]:
    """E5 + E6: 5-fold x 4-seed ensemble, causal TTA, bias shift, full refit, and ONE official test eval."""
    protocol = json.loads((ART_DIR / "protocol.json").read_text(encoding="utf-8"))
    top3 = json.loads((ART_DIR / "top3.json").read_text(encoding="utf-8"))
    winner = top3["winner"]
    cfg = winner["config"]
    seeds = protocol["seeds"]

    data = load_fd001_train(str(DATA_DIR)).sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    raw_feat = compute_causal_features(data, cfg["inputs"])
    cycles = data["cycle"].to_numpy(dtype=np.int64)
    truth = data["RUL_uncapped"].to_numpy(dtype=np.float32)
    active = np.asarray(protocol["evaluation_cuts"]["indices"], dtype=np.int64)
    all_eids = data["engine_id"].unique()
    outer_val_sets = [np.array(v) for v in protocol["outer_cv"]["val_engine_ids"]]

    ens_dir = ART_DIR / "ensemble"
    ens_dir.mkdir(parents=True, exist_ok=True)

    # 5 folds x 4 seeds = 20 models; collect OOF predictions for k_max in 0..4
    oof_preds_by_k = {k: [] for k in range(5)}
    oof_trues = []
    best_epochs = []
    fold_scalers = []

    for f_idx, v_eids in enumerate(outer_val_sets):
        tr_eids = np.array([e for e in all_eids if e not in set(v_eids)])
        val_idx = active[data["engine_id"].iloc[active].isin(v_eids).to_numpy()]
        oof_trues.append(truth[val_idx])
        fold_k_preds = {k: [] for k in range(5)}

        for s_idx, seed in enumerate(seeds):
            res = fit_fold(
                data, raw_feat, tr_eids, val_idx, cfg,
                seed=seed + f_idx * 1000, max_epochs=150, patience=20, use_swa=True,
            )
            best_epochs.append(res["best_epoch"])
            if s_idx == 0:
                fold_scalers.append({"mean": res["mean"].tolist(), "std": res["std"].tolist()})
            torch.save(res["state_dict"], ens_dir / f"fold{f_idx}_seed{seed}.pt")
            model = create_v7_model(cfg, raw_feat.shape[1])
            model.load_state_dict(res["state_dict"])
            scaled_all = ((raw_feat - res["mean"]) / res["std"]).astype(np.float32)
            for k in range(5):
                fold_k_preds[k].append(predict_indices_tta(model, scaled_all, cycles, val_idx, cfg, k_max=k))
        for k in range(5):
            oof_preds_by_k[k].append(np.mean(fold_k_preds[k], axis=0))
        print(f"[E5] Finished outer fold {f_idx}/5 (4 seeds)", flush=True)

    y_oof_true = np.concatenate(oof_trues)
    # Choose best (k_max, bias_shift) strictly on OOF predictions
    best_choice = None
    for k in range(5):
        p_k = np.concatenate(oof_preds_by_k[k])
        for shift in np.linspace(-5.0, 5.0, 41):
            p_adj = np.clip(p_k + shift, 0.0, float(cfg["cap"]))
            m = compute_metrics(p_adj, y_oof_true)
            if best_choice is None or m["rmse"] < best_choice["oof_metrics"]["rmse"]:
                best_choice = {"k_max": k, "bias_shift": float(round(shift, 4)), "oof_metrics": m}

    # Final refit on all 100 engines for median(best_epoch) * 1.1 epochs (4 seeds)
    refit_ep = max(20, int(round(float(np.median(best_epochs)) * 1.1)))
    full_mean = raw_feat.mean(axis=0).astype(np.float32)
    full_std = np.clip(raw_feat.std(axis=0), 1e-6, None).astype(np.float32)
    for seed in seeds:
        res_full = fit_fold(
            data, raw_feat, all_eids, None, cfg,
            seed=seed + 9000, max_epochs=refit_ep, patience=refit_ep, use_swa=True, refit_epochs=refit_ep,
        )
        torch.save(res_full["state_dict"], ens_dir / f"full_seed{seed}.pt")
    np.savez(ens_dir / "full_scaler.npz", mean=full_mean, std=full_std)

    bundle_meta = {
        "config": cfg,
        "seeds": seeds,
        "n_folds": 5,
        "n_sensor_features": int(raw_feat.shape[1]),
        "k_max": best_choice["k_max"],
        "bias_shift": best_choice["bias_shift"],
        "refit_epochs": refit_ep,
        "oof_metrics": best_choice["oof_metrics"],
        "fold_scalers": fold_scalers,
    }
    (ART_DIR / "ensemble_meta.json").write_text(json.dumps(bundle_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[E5] OOF 20-model ensemble RMSE={best_choice['oof_metrics']['rmse']:.4f} k_max={best_choice['k_max']} shift={best_choice['bias_shift']:+.2f}", flush=True)

    result = {"oof": best_choice["oof_metrics"], "k_max": best_choice["k_max"], "bias_shift": best_choice["bias_shift"], "config": cfg}
    if not evaluate_official:
        return result

    # E6: Official test evaluation — ONLY read here, ONCE
    from ml.common.cmapss import load_cmapss
    test_df = load_cmapss(DATA_DIR / "test_FD001.txt").sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    y_test_true = np.loadtxt(DATA_DIR / "RUL_FD001.txt", dtype=np.float64)
    test_raw = compute_causal_features(test_df, cfg["inputs"])
    test_cycles = test_df["cycle"].to_numpy(dtype=np.int64)
    last_indices = test_df.groupby("engine_id", sort=True).tail(1).index.to_numpy(dtype=np.int64)

    # Average predictions of all 20 CV-fold models + 4 full-refit models
    all_member_preds = []
    for f_idx in range(5):
        m_arr = np.asarray(fold_scalers[f_idx]["mean"], dtype=np.float32)
        s_arr = np.asarray(fold_scalers[f_idx]["std"], dtype=np.float32)
        scaled_test = ((test_raw - m_arr) / s_arr).astype(np.float32)
        for seed in seeds:
            model = create_v7_model(cfg, raw_feat.shape[1])
            model.load_state_dict(torch.load(ens_dir / f"fold{f_idx}_seed{seed}.pt", map_location="cpu", weights_only=True))
            all_member_preds.append(predict_indices_tta(model, scaled_test, test_cycles, last_indices, cfg, k_max=best_choice["k_max"]))

    scaled_test_full = ((test_raw - full_mean) / full_std).astype(np.float32)
    full_member_preds = []
    for seed in seeds:
        model = create_v7_model(cfg, raw_feat.shape[1])
        model.load_state_dict(torch.load(ens_dir / f"full_seed{seed}.pt", map_location="cpu", weights_only=True))
        full_member_preds.append(predict_indices_tta(model, scaled_test_full, test_cycles, last_indices, cfg, k_max=best_choice["k_max"]))

    pred_cv20 = np.clip(np.mean(all_member_preds, axis=0) + best_choice["bias_shift"], 0.0, float(cfg["cap"]))
    pred_full4 = np.clip(np.mean(full_member_preds, axis=0) + best_choice["bias_shift"], 0.0, float(cfg["cap"]))

    m_cv20 = compute_metrics(pred_cv20, y_test_true)
    m_full4 = compute_metrics(pred_full4, y_test_true)

    official = {
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": "Official FD001 test, 100 engines (last observed cycle), uncapped truth RUL_FD001.txt, predictions clipped to [0, cap]",
        "cap": cfg["cap"],
        "config": cfg,
        "k_max": best_choice["k_max"],
        "bias_shift": best_choice["bias_shift"],
        "oof_cv": best_choice["oof_metrics"],
        "official_test_cv20": m_cv20,
        "official_test_full_refit4": m_full4,
    }
    (ART_DIR / "official.json").write_text(json.dumps(official, indent=2) + "\n", encoding="utf-8")

    per_eng = pd.DataFrame({
        "engine_id": np.arange(1, len(y_test_true) + 1),
        "last_cycle": test_cycles[last_indices],
        "true_rul": y_test_true,
        "pred_cv20": pred_cv20,
        "pred_full4": pred_full4,
        "err_cv20": pred_cv20 - y_test_true,
    })
    per_eng.to_csv(ART_DIR / "per_engine.csv", index=False)

    # Save diagnostic plots
    plots_dir = ART_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(y_test_true, pred_cv20, alpha=0.8, s=28)
    ax.plot([0, 150], [0, 150], "r--", lw=1.2)
    ax.set_xlabel("True RUL (uncapped)")
    ax.set_ylabel("Predicted RUL (LSTM v7)")
    ax.set_title(f"LSTM v7 Official FD001 (RMSE={m_cv20['rmse']:.2f}, NASA={m_cv20['nasa_score_sum']:.1f})")
    fig.tight_layout()
    fig.savefig(plots_dir / "pred_vs_true.png", dpi=140)
    plt.close(fig)

    print(f"[E6] OFFICIAL TEST CV20: RMSE={m_cv20['rmse']:.4f} MAE={m_cv20['mae']:.4f} NASA={m_cv20['nasa_score_sum']:.2f}", flush=True)
    print(f"[E6] OFFICIAL TEST FULL4: RMSE={m_full4['rmse']:.4f} MAE={m_full4['mae']:.4f} NASA={m_full4['nasa_score_sum']:.2f}", flush=True)
    return official


def main() -> int:
    p = argparse.ArgumentParser(description="LSTM v7 GPU training & evaluation (Workstream E).")
    p.add_argument("--write-protocol", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--study", action="store_true")
    p.add_argument("--n-trials", type=int, default=60)
    p.add_argument("--max-epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--revalidate-top3", action="store_true")
    p.add_argument("--final", action="store_true")
    p.add_argument("--evaluate-official", action="store_true")
    args = p.parse_args()

    if args.write_protocol:
        write_protocol()
    if args.smoke:
        run_optuna_study(n_trials=2, max_epochs=6, patience=6, db_name="optuna_smoke.db", smoke=True)
    if args.study:
        run_optuna_study(n_trials=args.n_trials, max_epochs=args.max_epochs, patience=args.patience, db_name="optuna.db", smoke=False)
    if args.revalidate_top3:
        revalidate_top3(max_epochs=args.max_epochs, patience=args.patience)
    if args.final:
        run_final_and_official(evaluate_official=args.evaluate_official)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
