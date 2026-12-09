"""Stage 2: Focused refinement of cap, feature subset, hyperparameters, and ensembling on regime_ema15."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.cmapss import add_rul_labels, load_cmapss
from ml.common.preprocessing import RegimeNormalizer
from ml.common.splitting import split_engine_ids
from ml.xgboost.features import FEATURE_CONFIGS, feature_matrix, make_features
from ml.xgboost.model import REGULARIZED_PARAMS, build_model
from ml.xgboost.study import build_truncation_indices, evaluate_oof_predictions
from ml.xgboost.train import RANDOM_SEED, engine_kfold_splits, regression_metrics

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
STUDY_DIR = ROOT / "models" / "xgboost" / "experiments"
SPLIT_PATH = DATA_DIR / "splits" / "fd001_seed42.json"
PROGRESS_PATH = STUDY_DIR / "stage2_progress.json"


def _prepare_regime_ema_folds(
    raw_train: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    ema_span: int = 15,
    feature_config: str = "multiscale_ema_degradation",
) -> list[tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]]:
    """Fit RegimeNormalizer(ema_span=...) strictly inside each training fold."""
    fold_cache = []
    for f_idx, (tr_ids, va_ids) in enumerate(folds):
        t0 = time.perf_counter()
        tr_df = raw_train[raw_train["engine_id"].isin(tr_ids)].copy()
        va_df = raw_train[raw_train["engine_id"].isin(va_ids)].copy()

        norm = RegimeNormalizer(n_regimes=1, ema_span=ema_span, scaler_type="standard")
        tr_ren = tr_df.rename(columns={f"setting{i}": f"setting_{i}" for i in (1, 2, 3)})
        va_ren = va_df.rename(columns={f"setting{i}": f"setting_{i}" for i in (1, 2, 3)})
        tr_norm = norm.fit_transform(tr_ren).rename(columns={f"setting_{i}": f"setting{i}" for i in (1, 2, 3)}).drop(columns=["regime"])
        va_norm = norm.transform(va_ren).rename(columns={f"setting_{i}": f"setting{i}" for i in (1, 2, 3)}).drop(columns=["regime"])

        tr_feat = make_features(tr_norm, feature_config=feature_config)
        va_feat = make_features(va_norm, feature_config=feature_config)
        tr_mask = raw_train["engine_id"].isin(tr_ids).to_numpy()
        va_mask = raw_train["engine_id"].isin(va_ids).to_numpy()
        fold_cache.append((tr_feat, va_feat, tr_mask, va_mask))
        print(f"  Prepared fold {f_idx} in {time.perf_counter() - t0:.1f}s", flush=True)
    return fold_cache


def _eval_cached_folds(
    name: str,
    labeled: pd.DataFrame,
    y_uncapped: np.ndarray,
    fold_cache: list[tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]],
    trunc_indices: dict[str, np.ndarray],
    *,
    feature_config: str,
    rul_cap: int,
    model_params: dict,
    ema_span: int = 15,
) -> dict:
    t0 = time.perf_counter()
    y_target = np.minimum(y_uncapped, float(rul_cap))
    oof_raw = np.full(len(labeled), np.nan, dtype=np.float64)
    fold_ids = np.full(len(labeled), -1, dtype=np.int64)
    best_iters = []

    for f_idx, (tr_feat, va_feat, tr_mask, va_mask) in enumerate(fold_cache):
        X_tr = feature_matrix(tr_feat, feature_config=feature_config)
        X_va = feature_matrix(va_feat, feature_config=feature_config)
        y_tr = y_target[tr_mask]
        y_va_es = y_target[va_mask]
        model = build_model(random_state=RANDOM_SEED + f_idx, **model_params)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va_es)], verbose=False)
        oof_raw[va_mask] = model.predict(X_va)
        fold_ids[va_mask] = f_idx
        best_iters.append(int(model.best_iteration))

    metrics = evaluate_oof_predictions(labeled, y_uncapped, oof_raw, fold_ids, trunc_indices, rul_cap)
    m10 = metrics["final_cycle_partial_active_10cuts"]["clip_at_zero"]
    m10c = metrics["final_cycle_partial_active_10cuts"]["clip_to_training_cap"]
    m1 = metrics["final_cycle_partial_active_1cut"]["clip_at_zero"]
    st = metrics["fold_stability_active_10cuts"]
    dt = round(time.perf_counter() - t0, 2)
    print(
        f"  {name:38s} | act10(z)={m10['rmse']:6.3f} (std={st['clip_at_zero_rmse_std']:.3f}) "
        f"mae={m10['mae']:5.3f} nasa={m10['nasa_score']:7.1f} over={m10['overestimated_prediction_percentage']:4.1f}% | "
        f"act10(cap)={m10c['rmse']:6.3f} | act1={m1['rmse']:6.3f} | iters={best_iters} | {dt}s",
        flush=True,
    )
    return {
        "name": name,
        "ema_span": ema_span,
        "feature_config": feature_config,
        "feature_count": len(FEATURE_CONFIGS[feature_config]),
        "preprocessing_mode": f"regime_ema{ema_span}",
        "rul_cap": rul_cap,
        "model_params": model_params,
        "best_iterations": best_iters,
        "median_best_iteration": int(np.median(best_iters)),
        "duration_seconds": dt,
        "metrics": metrics,
    }


def _nested_holdout_ensemble_comparison(
    raw_train: pd.DataFrame,
    *,
    ema_span: int,
    feature_config: str,
    rul_cap: int,
    model_params: dict,
) -> dict:
    """Compare single 80-engine model vs nested 5-fold ensemble on the 20 unseen validation engines."""
    engine_ids = np.sort(raw_train["engine_id"].unique())
    tr_ids, va_ids = split_engine_ids(engine_ids, split_path=SPLIT_PATH)
    tr_df = raw_train[raw_train["engine_id"].isin(tr_ids)].copy()
    va_df = raw_train[raw_train["engine_id"].isin(va_ids)].copy()
    va_labeled = add_rul_labels(va_df, cap=None)
    y_va_uncapped = va_labeled["RUL"].to_numpy(dtype=np.float32)

    trunc_va = build_truncation_indices(va_labeled.reset_index(drop=True), n_cuts=10, seed=RANDOM_SEED)
    act10_idx = trunc_va["active_multi"]
    act1_idx = trunc_va["active_single"]

    sub_tr_ids, sub_es_ids = split_engine_ids(tr_ids, validation_fraction=0.2, random_state=RANDOM_SEED)
    norm_s = RegimeNormalizer(n_regimes=1, ema_span=ema_span, scaler_type="standard")
    s_tr = norm_s.fit_transform(tr_df[tr_df["engine_id"].isin(sub_tr_ids)].rename(columns={f"setting{i}": f"setting_{i}" for i in (1, 2, 3)})).rename(columns={f"setting_{i}": f"setting{i}" for i in (1, 2, 3)}).drop(columns=["regime"])
    s_es = norm_s.transform(tr_df[tr_df["engine_id"].isin(sub_es_ids)].rename(columns={f"setting{i}": f"setting_{i}" for i in (1, 2, 3)})).rename(columns={f"setting_{i}": f"setting{i}" for i in (1, 2, 3)}).drop(columns=["regime"])
    s_va = norm_s.transform(va_df.rename(columns={f"setting{i}": f"setting_{i}" for i in (1, 2, 3)})).rename(columns={f"setting_{i}": f"setting{i}" for i in (1, 2, 3)}).drop(columns=["regime"])

    X_str = feature_matrix(make_features(s_tr, feature_config), feature_config)
    X_ses = feature_matrix(make_features(s_es, feature_config), feature_config)
    X_sva = feature_matrix(make_features(s_va, feature_config), feature_config)
    y_str = add_rul_labels(s_tr, cap=rul_cap)["RUL"].to_numpy(dtype=np.float32)
    y_ses = add_rul_labels(s_es, cap=rul_cap)["RUL"].to_numpy(dtype=np.float32)

    single_model = build_model(random_state=RANDOM_SEED, **model_params)
    single_model.fit(X_str, y_str, eval_set=[(X_ses, y_ses)], verbose=False)
    single_preds = np.maximum(single_model.predict(X_sva), 0.0)

    sub_folds = engine_kfold_splits(tr_ids, n_splits=5, random_state=RANDOM_SEED)
    fold_preds = []
    for f_idx, (f_tr_ids, f_va_ids) in enumerate(sub_folds):
        norm_f = RegimeNormalizer(n_regimes=1, ema_span=ema_span, scaler_type="standard")
        f_tr = norm_f.fit_transform(tr_df[tr_df["engine_id"].isin(f_tr_ids)].rename(columns={f"setting{i}": f"setting_{i}" for i in (1, 2, 3)})).rename(columns={f"setting_{i}": f"setting{i}" for i in (1, 2, 3)}).drop(columns=["regime"])
        f_es = norm_f.transform(tr_df[tr_df["engine_id"].isin(f_va_ids)].rename(columns={f"setting{i}": f"setting_{i}" for i in (1, 2, 3)})).rename(columns={f"setting_{i}": f"setting{i}" for i in (1, 2, 3)}).drop(columns=["regime"])
        f_va = norm_f.transform(va_df.rename(columns={f"setting{i}": f"setting_{i}" for i in (1, 2, 3)})).rename(columns={f"setting_{i}": f"setting{i}" for i in (1, 2, 3)}).drop(columns=["regime"])

        X_ftr = feature_matrix(make_features(f_tr, feature_config), feature_config)
        X_fes = feature_matrix(make_features(f_es, feature_config), feature_config)
        X_fva = feature_matrix(make_features(f_va, feature_config), feature_config)
        y_ftr = add_rul_labels(f_tr, cap=rul_cap)["RUL"].to_numpy(dtype=np.float32)
        y_fes = add_rul_labels(f_es, cap=rul_cap)["RUL"].to_numpy(dtype=np.float32)

        m = build_model(random_state=RANDOM_SEED + f_idx, **model_params)
        m.fit(X_ftr, y_ftr, eval_set=[(X_fes, y_fes)], verbose=False)
        fold_preds.append(m.predict(X_fva))

    ens_preds = np.maximum(np.mean(fold_preds, axis=0), 0.0)
    return {
        "holdout_engines": len(va_ids),
        "single_80engine_model": {
            "act10": regression_metrics(y_va_uncapped[act10_idx], single_preds[act10_idx]),
            "act1": regression_metrics(y_va_uncapped[act1_idx], single_preds[act1_idx]),
        },
        "nested_5fold_ensemble": {
            "act10": regression_metrics(y_va_uncapped[act10_idx], ens_preds[act10_idx]),
            "act1": regression_metrics(y_va_uncapped[act1_idx], ens_preds[act1_idx]),
        },
    }


def main() -> None:
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    raw_train = load_cmapss(DATA_DIR / "train_FD001.txt")
    labeled = add_rul_labels(raw_train, cap=None)
    y_uncapped = labeled["RUL"].to_numpy(dtype=np.float32)
    engine_ids = np.sort(raw_train["engine_id"].unique())
    folds = engine_kfold_splits(engine_ids, n_splits=5, random_state=RANDOM_SEED)
    trunc_indices = build_truncation_indices(labeled, n_cuts=10, seed=RANDOM_SEED)

    print("Preparing regime_ema15 5-fold feature matrices (prior Stage 2A verified span 15 < 20 < 10)...", flush=True)
    cache15 = _prepare_regime_ema_folds(raw_train, folds, ema_span=15)

    results: list[dict] = []

    def _save_progress() -> None:
        PROGRESS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n=== STAGE 2A: Feature Subset & RUL Cap on regime_ema15 (5-fold CV) ===", flush=True)
    specs_2a = [
        ("span15_full_cap125_reg", "multiscale_ema_degradation", 125),
        ("span15_no_cycle_cap125_reg", "multiscale_ema_degradation_no_cycle", 125),
        ("span15_full_cap120_reg", "multiscale_ema_degradation", 120),
        ("span15_full_cap130_reg", "multiscale_ema_degradation", 130),
    ]
    for name, fc, cap in specs_2a:
        results.append(
            _eval_cached_folds(
                name, labeled, y_uncapped, cache15, trunc_indices,
                feature_config=fc, rul_cap=cap, model_params=dict(REGULARIZED_PARAMS), ema_span=15,
            )
        )
        _save_progress()

    best_2a = min(results, key=lambda r: r["metrics"]["final_cycle_partial_active_10cuts"]["clip_at_zero"]["rmse"])
    best_fc = best_2a["feature_config"]
    best_cap = best_2a["rul_cap"]
    print(f"\n=== STAGE 2B: Hyperparameter Search on regime_ema15 + {best_fc} + cap={best_cap} ===", flush=True)

    hp_grid = [
        ("hp_d2_col045_mc5", {"n_estimators": 2000, "max_depth": 2, "learning_rate": 0.03, "min_child_weight": 5, "subsample": 0.75, "colsample_bytree": 0.45, "reg_alpha": 1.0, "reg_lambda": 5.0, "gamma": 0.0, "early_stopping_rounds": 60}),
        ("hp_d3_col04_mc8", {"n_estimators": 2000, "max_depth": 3, "learning_rate": 0.03, "min_child_weight": 8, "subsample": 0.75, "colsample_bytree": 0.4, "reg_alpha": 1.0, "reg_lambda": 5.0, "gamma": 0.0, "early_stopping_rounds": 60}),
        ("hp_d3_col055_mc10_l10", {"n_estimators": 2000, "max_depth": 3, "learning_rate": 0.03, "min_child_weight": 10, "subsample": 0.75, "colsample_bytree": 0.55, "reg_alpha": 2.0, "reg_lambda": 10.0, "gamma": 0.5, "early_stopping_rounds": 60}),
        ("hp_d4_col045_mc10_l8", {"n_estimators": 2000, "max_depth": 4, "learning_rate": 0.03, "min_child_weight": 10, "subsample": 0.75, "colsample_bytree": 0.45, "reg_alpha": 1.5, "reg_lambda": 8.0, "gamma": 0.2, "early_stopping_rounds": 60}),
        ("hp_d4_col03_mc12_l12", {"n_estimators": 2000, "max_depth": 4, "learning_rate": 0.03, "min_child_weight": 12, "subsample": 0.7, "colsample_bytree": 0.3, "reg_alpha": 2.0, "reg_lambda": 12.0, "gamma": 0.5, "early_stopping_rounds": 60}),
        ("hp_d5_col035_mc15_l12", {"n_estimators": 2000, "max_depth": 5, "learning_rate": 0.03, "min_child_weight": 15, "subsample": 0.7, "colsample_bytree": 0.35, "reg_alpha": 2.0, "reg_lambda": 12.0, "gamma": 0.5, "early_stopping_rounds": 60}),
    ]
    hp_results = []
    for hp_name, params in hp_grid:
        r = _eval_cached_folds(
            hp_name, labeled, y_uncapped, cache15, trunc_indices,
            feature_config=best_fc, rul_cap=best_cap, model_params=params, ema_span=15,
        )
        results.append(r)
        hp_results.append(r)
        _save_progress()

    top_hp = min(hp_results, key=lambda r: r["metrics"]["final_cycle_partial_active_10cuts"]["clip_at_zero"]["rmse"])
    base_p = dict(top_hp["model_params"])
    print(f"\nRefining around top Stage 2B candidate: {top_hp['name']}...", flush=True)
    refinements = [
        ("refine_lr02_es80", {**base_p, "learning_rate": 0.02, "n_estimators": 2500, "early_stopping_rounds": 80}),
        ("refine_reg_stronger", {**base_p, "reg_alpha": base_p["reg_alpha"] + 2.0, "reg_lambda": base_p["reg_lambda"] + 5.0}),
    ]
    for r_name, r_params in refinements:
        results.append(
            _eval_cached_folds(
                r_name, labeled, y_uncapped, cache15, trunc_indices,
                feature_config=best_fc, rul_cap=best_cap, model_params=r_params, ema_span=15,
            )
        )
        _save_progress()

    winner = min(results, key=lambda r: r["metrics"]["final_cycle_partial_active_10cuts"]["clip_at_zero"]["rmse"])
    print(f"\n=== STAGE 2C: Nested Holdout Comparison (Single vs 5-Fold Ensemble) for {winner['name']} ===", flush=True)
    holdout_cmp = _nested_holdout_ensemble_comparison(
        raw_train,
        ema_span=15,
        feature_config=winner["feature_config"],
        rul_cap=winner["rul_cap"],
        model_params=winner["model_params"],
    )
    print("Holdout comparison:", json.dumps(holdout_cmp, indent=2), flush=True)

    payload = {
        "winner_name": winner["name"],
        "winner": winner,
        "holdout_single_vs_ensemble": holdout_cmp,
        "all_runs": results,
    }
    out_path = STUDY_DIR / "stage2_optimization_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Stage 2 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
