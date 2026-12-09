"""Train, package, and perform one-time official test evaluation for the final Stage-2 XGBoost ensemble."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.common.cmapss import add_rul_labels, load_cmapss
from .features import FEATURE_CONFIGS, feature_matrix, make_features
from .model import build_model
from .predict import XGBoostInferenceBundle, predict_with_latency
from .preprocessing import XGBoostPreprocessor
from .study import build_truncation_indices, evaluate_oof_predictions
from .train import RANDOM_SEED, engine_kfold_splits, regression_metrics

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
XGB_DIR = ROOT / "models" / "xgboost"
FINAL_DIR = XGB_DIR / "final_ensemble"
PLOTS_DIR = XGB_DIR / "plots"
EXP_DIR = XGB_DIR / "experiments"

FINAL_CONFIG = {
    "model_version": "2.0.0-stage2-5fold",
    "dataset": "NASA C-MAPSS FD001",
    "selection_source": "models/xgboost/experiments/stage2_optimization_results.json (refine_lr02_es80)",
    "feature_config": "multiscale_ema_degradation",
    "preprocessing_mode": "regime_ema15",
    "rul_cap": 130,
    "cv_folds": 5,
    "random_seed": RANDOM_SEED,
    "target_convention": "training_target = min(real_RUL, 130); evaluation_truth = uncapped real_RUL",
    "model_params": {
        "n_estimators": 2500,
        "max_depth": 4,
        "learning_rate": 0.02,
        "min_child_weight": 10,
        "subsample": 0.75,
        "colsample_bytree": 0.45,
        "reg_alpha": 1.5,
        "reg_lambda": 8.0,
        "gamma": 0.2,
        "early_stopping_rounds": 80,
    },
}


def _save_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    importance: dict[str, float],
    plots_dir: Path,
) -> dict[str, str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    order = np.argsort(y_true)

    # 1. Prediction vs Actual plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(y_true[order], label="Actual RUL (uncapped)", color="#1a365d", linewidth=2)
    axes[0].plot(y_pred[order], label="Predicted RUL (XGBoost 5-fold)", color="#d97706", alpha=0.85)
    axes[0].set(xlabel="Test Engine (sorted by actual RUL)", ylabel="RUL (cycles)", title="FD001 Official Test: Sorted Actual vs Predicted")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    lim = max(float(y_true.max()), float(y_pred.max()), 135.0)
    axes[1].scatter(y_true, y_pred, alpha=0.75, color="#2563eb", edgecolors="white", s=36)
    axes[1].plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Perfect Prediction")
    axes[1].set(xlabel="Actual RUL (cycles)", ylabel="Predicted RUL (cycles)", title="FD001 Official Test: Predicted vs Actual")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    p_pred = plots_dir / "final_pred_vs_actual.png"
    fig.tight_layout()
    fig.savefig(p_pred, dpi=150)
    plt.close(fig)

    # 2. Residual distribution plot
    errors = y_pred - y_true
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(errors, bins=24, color="#2563eb", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax.axvline(float(np.mean(errors)), color="#dc2626", linestyle=":", linewidth=1.5, label=f"Mean error = {np.mean(errors):.2f}")
    ax.set(
        xlabel="Signed Error (Predicted - Actual RUL) | <0 Early | >0 Late",
        ylabel="Engine Count",
        title="FD001 Official Test Residual Distribution (XGBoost 5-Fold)",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    p_res = plots_dir / "final_residuals.png"
    fig.tight_layout()
    fig.savefig(p_res, dpi=150)
    plt.close(fig)

    # 3. Top-20 feature importance plot
    top_items = list(importance.items())[:20][::-1]
    names = [k for k, _ in top_items]
    vals = [v for _, v in top_items]
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    ax.barh(names, vals, color="#0d9488")
    ax.set(xlabel="Mean Gain Importance (5-Fold Average)", title="Top 20 XGBoost Features (FD001)")
    ax.grid(axis="x", alpha=0.3)
    p_imp = plots_dir / "final_feature_importance.png"
    fig.tight_layout()
    fig.savefig(p_imp, dpi=150)
    plt.close(fig)

    return {
        "pred_vs_actual": str(p_pred.relative_to(ROOT)).replace("\\", "/"),
        "residuals": str(p_res.relative_to(ROOT)).replace("\\", "/"),
        "feature_importance": str(p_imp.relative_to(ROOT)).replace("\\", "/"),
    }


def _build_experiment_comparison(final_oof_metrics: dict, final_test_metrics: dict) -> dict:
    records = []
    hist_baseline = XGB_DIR / "results.json"
    if hist_baseline.exists():
        b = json.loads(hist_baseline.read_text(encoding="utf-8"))
        records.append({
            "experiment": "legacy_baseline_18f_cap125",
            "protocol_note": "80/20 engine split; all-cycle validation RMSE reported against CAPPED target; official test evaluated on single model",
            "val_all_cycles_rmse": b["validation_metrics_all_cycles"]["rmse"],
            "test_rmse": b["official_test_metrics_one_final_row_per_engine"]["rmse"],
            "test_mae": b["official_test_metrics_one_final_row_per_engine"]["mae"],
        })
    s1_path = EXP_DIR / "stage1_ablation_results.json"
    if s1_path.exists():
        for r in json.loads(s1_path.read_text(encoding="utf-8")):
            m10 = r["metrics"]["final_cycle_partial_active_10cuts"]["clip_at_zero"]
            m1 = r["metrics"]["final_cycle_partial_active_1cut"]["clip_at_zero"]
            records.append({
                "experiment": f"stage1:{r['name']}",
                "feature_config": r["feature_config"],
                "feature_count": r["feature_count"],
                "preprocessing_mode": r["preprocessing_mode"],
                "rul_cap": r["rul_cap"],
                "val_partial_active_10cuts_rmse": m10["rmse"],
                "val_partial_active_10cuts_mae": m10["mae"],
                "val_partial_active_10cuts_nasa": m10["nasa_score"],
                "val_partial_active_1cut_rmse": m1["rmse"],
            })
    s2_path = EXP_DIR / "stage2_optimization_results.json"
    if s2_path.exists():
        s2 = json.loads(s2_path.read_text(encoding="utf-8"))
        for r in s2.get("all_runs", []):
            m10 = r["metrics"]["final_cycle_partial_active_10cuts"]["clip_at_zero"]
            m1 = r["metrics"]["final_cycle_partial_active_1cut"]["clip_at_zero"]
            records.append({
                "experiment": f"stage2:{r['name']}",
                "feature_config": r["feature_config"],
                "feature_count": r["feature_count"],
                "preprocessing_mode": r["preprocessing_mode"],
                "rul_cap": r["rul_cap"],
                "val_partial_active_10cuts_rmse": m10["rmse"],
                "val_partial_active_10cuts_mae": m10["mae"],
                "val_partial_active_10cuts_nasa": m10["nasa_score"],
                "val_partial_active_1cut_rmse": m1["rmse"],
            })
    records.append({
        "experiment": "final_5fold_ensemble_v2",
        "feature_config": FINAL_CONFIG["feature_config"],
        "feature_count": len(FEATURE_CONFIGS[FINAL_CONFIG["feature_config"]]),
        "preprocessing_mode": FINAL_CONFIG["preprocessing_mode"],
        "rul_cap": FINAL_CONFIG["rul_cap"],
        "val_partial_active_10cuts_rmse": final_oof_metrics["final_cycle_partial_active_10cuts"]["clip_to_training_cap"]["rmse"],
        "val_partial_active_1cut_rmse": final_oof_metrics["final_cycle_partial_active_1cut"]["clip_to_training_cap"]["rmse"],
        "test_rmse_clip_cap": final_test_metrics["clip_to_training_cap"]["rmse"],
        "test_mae_clip_cap": final_test_metrics["clip_to_training_cap"]["mae"],
        "test_nasa_clip_cap": final_test_metrics["clip_to_training_cap"]["nasa_score"],
    })
    return {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "experiments": records}


def train_and_evaluate_final() -> dict:
    t_start = time.perf_counter()
    raw_train = load_cmapss(DATA_DIR / "train_FD001.txt")
    raw_test = load_cmapss(DATA_DIR / "test_FD001.txt")
    y_test = np.loadtxt(DATA_DIR / "RUL_FD001.txt", dtype=np.float64).reshape(-1)
    if len(y_test) != raw_test["engine_id"].nunique():
        raise ValueError("Official FD001 test label count mismatch")

    labeled = add_rul_labels(raw_train, cap=None)
    y_uncapped = labeled["RUL"].to_numpy(dtype=np.float32)
    cap = int(FINAL_CONFIG["rul_cap"])
    y_target = np.minimum(y_uncapped, float(cap))
    feature_config = FINAL_CONFIG["feature_config"]
    prep_mode = FINAL_CONFIG["preprocessing_mode"]
    feature_cols = list(FEATURE_CONFIGS[feature_config])
    params = dict(FINAL_CONFIG["model_params"])

    engine_ids = np.sort(raw_train["engine_id"].unique())
    folds = engine_kfold_splits(engine_ids, n_splits=5, random_state=RANDOM_SEED)
    trunc_indices = build_truncation_indices(labeled, n_cuts=10, seed=RANDOM_SEED)

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    oof_raw = np.full(len(raw_train), np.nan, dtype=np.float64)
    fold_ids = np.full(len(raw_train), -1, dtype=np.int64)
    fold_records = []
    models = []

    for f_idx, (tr_ids, va_ids) in enumerate(folds):
        assert set(tr_ids).isdisjoint(set(va_ids)), f"Fold {f_idx} engine leakage!"
        tr_mask = raw_train["engine_id"].isin(tr_ids).to_numpy()
        va_mask = raw_train["engine_id"].isin(va_ids).to_numpy()

        prep = XGBoostPreprocessor(mode=prep_mode)
        tr_prepped = prep.fit_transform(raw_train.loc[tr_mask].copy())
        va_prepped = prep.transform(raw_train.loc[va_mask].copy())
        X_tr = feature_matrix(make_features(tr_prepped, feature_config), feature_config)
        X_va = feature_matrix(make_features(va_prepped, feature_config), feature_config)

        model = build_model(random_state=RANDOM_SEED + f_idx, **params)
        model.fit(X_tr, y_target[tr_mask], eval_set=[(X_va, y_target[va_mask])], verbose=False)
        oof_raw[va_mask] = model.predict(X_va)
        fold_ids[va_mask] = f_idx
        models.append(model)

        fold_meta = {
            "model_version": FINAL_CONFIG["model_version"],
            "dataset": FINAL_CONFIG["dataset"],
            "fold": f_idx,
            "feature_config": feature_config,
            "feature_columns": feature_cols,
            "preprocessing_mode": prep_mode,
            "rul_cap": cap,
            "model_params": params,
            "best_iteration": int(model.best_iteration),
            "train_engine_ids": [int(x) for x in tr_ids],
            "validation_engine_ids": [int(x) for x in va_ids],
        }
        model.save_model(str(FINAL_DIR / f"fold_{f_idx}.json"))
        joblib.dump(prep, FINAL_DIR / f"fold_{f_idx}_normalizer.joblib")
        joblib.dump(fold_meta, FINAL_DIR / f"fold_{f_idx}_metadata.joblib")
        fold_records.append({
            "fold": f_idx,
            "best_iteration": int(model.best_iteration),
            "n_train_engines": len(tr_ids),
            "n_val_engines": len(va_ids),
        })

    assert not np.isnan(oof_raw).any(), "Incomplete OOF predictions"
    training_duration = round(time.perf_counter() - t_start, 3)

    bundle_meta = {
        "model_version": FINAL_CONFIG["model_version"],
        "dataset": FINAL_CONFIG["dataset"],
        "feature_config": feature_config,
        "feature_columns": feature_cols,
        "preprocessing_mode": prep_mode,
        "rul_cap": cap,
        "cv_folds": 5,
        "random_seed": RANDOM_SEED,
        "target_convention": FINAL_CONFIG["target_convention"],
        "model_params": params,
        "best_iterations": [r["best_iteration"] for r in fold_records],
    }
    joblib.dump(bundle_meta, FINAL_DIR / "xgboost_metadata.joblib")

    oof_metrics = evaluate_oof_predictions(labeled, y_uncapped, oof_raw, fold_ids, trunc_indices, cap)

    # Feature importance averaged over 5 folds
    totals = np.zeros(len(feature_cols), dtype=np.float64)
    for m in models:
        totals += m.feature_importances_
    totals /= len(models)
    importance = {
        col: float(val)
        for col, val in sorted(zip(feature_cols, totals), key=lambda kv: kv[1], reverse=True)
    }
    (XGB_DIR / "feature_importance.json").write_text(json.dumps(importance, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame([{"feature": k, "importance": v} for k, v in importance.items()]).to_csv(
        XGB_DIR / "feature_importance.csv", index=False
    )

    # One-time official FD001 test evaluation using packaged bundle
    test_pred_df, latency_stats = predict_with_latency(raw_test, model_path=FINAL_DIR)
    test_pred_df.insert(1, "actual_rul", y_test)
    test_csv = XGB_DIR / "final_test_predictions.csv"
    test_pred_df.to_csv(test_csv, index=False)

    # Verify streaming adapter agrees identically with batch predict_frame on a test engine
    bundle = XGBoostInferenceBundle(FINAL_DIR)
    e31_stream = bundle.predict_from_dataframe(raw_test[raw_test["engine_id"] == 31])
    e31_batch = float(test_pred_df.loc[test_pred_df["engine_id"] == 31, "predicted_rul"].iloc[0])
    assert abs(e31_stream - e31_batch) < 1e-4, f"Stream/batch mismatch: {e31_stream} vs {e31_batch}"

    raw_ens = test_pred_df["prediction_raw_ensemble"].to_numpy(dtype=np.float64)
    test_metrics = {
        "unclipped": regression_metrics(y_test, raw_ens),
        "clip_at_zero": regression_metrics(y_test, np.maximum(raw_ens, 0.0)),
        "clip_to_training_cap": regression_metrics(y_test, np.clip(raw_ens, 0.0, float(cap))),
    }

    plots = _save_plots(
        y_test,
        test_pred_df["predicted_rul"].to_numpy(dtype=np.float64),
        importance,
        PLOTS_DIR,
    )

    manifest = {
        **FINAL_CONFIG,
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "folds": fold_records,
        "training_duration_seconds": training_duration,
        "inference_latency": latency_stats,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (FINAL_DIR / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    final_metrics_payload = {
        "model_version": FINAL_CONFIG["model_version"],
        "dataset": FINAL_CONFIG["dataset"],
        "artifact_dir": str(FINAL_DIR.relative_to(ROOT)).replace("\\", "/"),
        "feature_config": feature_config,
        "feature_count": len(feature_cols),
        "preprocessing_mode": prep_mode,
        "rul_cap": cap,
        "training_duration_seconds": training_duration,
        "inference_latency": latency_stats,
        "oof_validation_metrics": oof_metrics,
        "official_test_metrics": test_metrics,
        "plots": plots,
        "test_predictions_csv": str(test_csv.relative_to(ROOT)).replace("\\", "/"),
        "stream_vs_batch_check_engine31": {"stream": e31_stream, "batch": e31_batch},
    }
    (XGB_DIR / "final_metrics.json").write_text(json.dumps(final_metrics_payload, indent=2) + "\n", encoding="utf-8")

    comparison = _build_experiment_comparison(oof_metrics, test_metrics)
    (EXP_DIR / "experiment_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    print("=== FINAL 5-FOLD XGBOOST ENSEMBLE SUMMARY ===", flush=True)
    print(f"Artifact dir: {FINAL_DIR}", flush=True)
    print(f"Best iterations: {bundle_meta['best_iterations']}", flush=True)
    print(f"5-fold OOF active_10cuts (clip_to_cap): RMSE={oof_metrics['final_cycle_partial_active_10cuts']['clip_to_training_cap']['rmse']:.3f}, MAE={oof_metrics['final_cycle_partial_active_10cuts']['clip_to_training_cap']['mae']:.3f}", flush=True)
    print(f"Official Test (clip_to_cap={cap}): RMSE={test_metrics['clip_to_training_cap']['rmse']:.3f}, MAE={test_metrics['clip_to_training_cap']['mae']:.3f}, NASA={test_metrics['clip_to_training_cap']['nasa_score']:.1f}, Over={test_metrics['clip_to_training_cap']['overestimated_prediction_percentage']:.1f}%", flush=True)
    print(f"Official Test (clip_at_zero): RMSE={test_metrics['clip_at_zero']['rmse']:.3f}, MAE={test_metrics['clip_at_zero']['mae']:.3f}, NASA={test_metrics['clip_at_zero']['nasa_score']:.1f}", flush=True)
    print(f"Inference latency: {latency_stats}", flush=True)
    return final_metrics_payload


if __name__ == "__main__":
    train_and_evaluate_final()
