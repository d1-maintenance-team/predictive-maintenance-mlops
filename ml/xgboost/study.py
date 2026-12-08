"""Reproducible XGBoost ablation and hyperparameter optimization study on FD001."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.cmapss import add_rul_labels, load_cmapss
from ml.common.splitting import split_engine_ids
from ml.xgboost.features import FEATURE_CONFIGS, feature_matrix, make_features
from ml.xgboost.model import BASELINE_PARAMS, REGULARIZED_PARAMS, build_model
from ml.xgboost.preprocessing import XGBoostPreprocessor
from ml.xgboost.train import RANDOM_SEED, engine_kfold_splits, regression_metrics

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
STUDY_DIR = ROOT / "models" / "xgboost" / "experiments"
SPLIT_PATH = DATA_DIR / "splits" / "fd001_seed42.json"


def build_truncation_indices(frame: pd.DataFrame, *, n_cuts: int = 10, seed: int = RANDOM_SEED) -> dict[str, np.ndarray]:
    """Build deterministic partial-trajectory final-cycle row indices per engine.

    Never inspects test data; operates strictly on complete training trajectories.
    """
    active_single = []
    active_multi = []
    full_single = []
    eol_single = []

    for eid, grp in frame.groupby("engine_id", sort=True):
        indices = grp.index.to_numpy()
        cycles = grp["cycle"].to_numpy()
        max_c = int(cycles[-1])
        rng = np.random.default_rng(seed + int(eid))

        # Full-range single partial cut in [31, max_c - 1]
        c_full = int(rng.integers(31, max_c))
        full_single.append(int(indices[cycles == c_full][0]))

        # Active-window partial cuts in [max(31, max_c - 150), max_c - 1]
        low_act = max(31, max_c - 150)
        cuts = rng.integers(low_act, max_c, size=n_cuts, endpoint=False)
        active_single.append(int(indices[cycles == int(cuts[0])][0]))
        for c in cuts:
            active_multi.append(int(indices[cycles == int(c)][0]))

        # End-of-life final cycle (RUL == 0)
        eol_single.append(int(indices[-1]))

    return {
        "active_single": np.asarray(active_single, dtype=np.int64),
        "active_multi": np.asarray(active_multi, dtype=np.int64),
        "full_single": np.asarray(full_single, dtype=np.int64),
        "eol_single": np.asarray(eol_single, dtype=np.int64),
    }


def evaluate_oof_predictions(
    frame: pd.DataFrame,
    y_uncapped: np.ndarray,
    oof_raw: np.ndarray,
    fold_ids: np.ndarray,
    trunc_indices: dict[str, np.ndarray],
    cap: int | None,
) -> dict:
    """Compute primary final-cycle and secondary diagnostic metrics across clipping policies."""
    def _eval_slice(idx: np.ndarray, pred_vec: np.ndarray) -> dict:
        return regression_metrics(y_uncapped[idx], pred_vec[idx])

    def _by_policy(idx: np.ndarray) -> dict:
        out = {
            "unclipped": _eval_slice(idx, oof_raw),
            "clip_at_zero": _eval_slice(idx, np.maximum(oof_raw, 0.0)),
        }
        if cap is not None:
            out["clip_to_training_cap"] = _eval_slice(idx, np.clip(oof_raw, 0.0, float(cap)))
        return out

    # Per-fold stability on active_multi under clip_at_zero and clip_to_training_cap
    act_idx = trunc_indices["active_multi"]
    act_folds = fold_ids[act_idx]
    fold_rmse_zero = []
    fold_rmse_cap = []
    fold_nasa_zero = []
    for f in sorted(np.unique(fold_ids)):
        f_mask = act_folds == f
        idx_f = act_idx[f_mask]
        m_z = regression_metrics(y_uncapped[idx_f], np.maximum(oof_raw[idx_f], 0.0))
        fold_rmse_zero.append(m_z["rmse"])
        fold_nasa_zero.append(m_z["nasa_score"])
        if cap is not None:
            m_c = regression_metrics(y_uncapped[idx_f], np.clip(oof_raw[idx_f], 0.0, float(cap)))
            fold_rmse_cap.append(m_c["rmse"])

    all_idx = np.arange(len(frame), dtype=np.int64)
    return {
        "final_cycle_partial_active_10cuts": _by_policy(trunc_indices["active_multi"]),
        "final_cycle_partial_active_1cut": _by_policy(trunc_indices["active_single"]),
        "final_cycle_partial_full_1cut": _by_policy(trunc_indices["full_single"]),
        "final_cycle_eol": _by_policy(trunc_indices["eol_single"]),
        "all_cycles": _by_policy(all_idx),
        "fold_stability_active_10cuts": {
            "clip_at_zero_rmse_per_fold": fold_rmse_zero,
            "clip_at_zero_rmse_mean": float(np.mean(fold_rmse_zero)),
            "clip_at_zero_rmse_std": float(np.std(fold_rmse_zero)),
            "clip_at_zero_nasa_mean": float(np.mean(fold_nasa_zero)),
            "clip_to_cap_rmse_mean": float(np.mean(fold_rmse_cap)) if fold_rmse_cap else None,
            "clip_to_cap_rmse_std": float(np.std(fold_rmse_cap)) if fold_rmse_cap else None,
        },
    }


def run_cv_experiment(
    raw_train: pd.DataFrame,
    *,
    feature_config: str,
    preprocessing_mode: str,
    rul_cap: int | None,
    model_params: dict,
    folds: list[tuple[np.ndarray, np.ndarray]],
    trunc_indices: dict[str, np.ndarray],
    cached_raw_features: dict[tuple[str, str], pd.DataFrame] | None = None,
    objective: str = "reg:squarederror",
) -> dict:
    """Run leak-free 5-fold engine CV for a single configuration."""
    t0 = time.perf_counter()
    labeled = add_rul_labels(raw_train, cap=None)
    y_uncapped = labeled["RUL"].to_numpy(dtype=np.float32)
    y_train_target = y_uncapped if rul_cap is None else np.minimum(y_uncapped, float(rul_cap))
    cols = FEATURE_CONFIGS[feature_config]

    # For stateless preprocessing ('raw', 'raw_ema15'), features can be precomputed once safely
    # because all operations are strictly causal per-engine. For stateful preprocessing
    # ('regime_*'), scaler MUST be fit inside each training fold!
    is_stateless = preprocessing_mode in ("raw", "raw_ema15")
    precomputed_X: pd.DataFrame | None = None
    if is_stateless:
        key = (preprocessing_mode, feature_config)
        full_key = (preprocessing_mode, "__full_feat_df__")
        if cached_raw_features is not None and key in cached_raw_features:
            precomputed_X = cached_raw_features[key]
        else:
            if cached_raw_features is not None and full_key in cached_raw_features:
                feat_df = cached_raw_features[full_key]
            else:
                prep = XGBoostPreprocessor(mode=preprocessing_mode)
                prepped = prep.fit_transform(raw_train)
                feat_df = make_features(prepped, feature_config="multiscale_ema_degradation")
                if cached_raw_features is not None:
                    cached_raw_features[full_key] = feat_df
            precomputed_X = feature_matrix(feat_df, feature_config=feature_config)
            if cached_raw_features is not None:
                cached_raw_features[key] = precomputed_X

    oof_raw = np.full(len(raw_train), np.nan, dtype=np.float64)
    fold_ids = np.full(len(raw_train), -1, dtype=np.int64)
    best_iters = []

    for f_idx, (tr_ids, va_ids) in enumerate(folds):
        tr_mask = raw_train["engine_id"].isin(tr_ids).to_numpy()
        va_mask = raw_train["engine_id"].isin(va_ids).to_numpy()
        if is_stateless:
            assert precomputed_X is not None
            X_tr = precomputed_X.iloc[tr_mask]
            X_va = precomputed_X.iloc[va_mask]
        else:
            prep = XGBoostPreprocessor(mode=preprocessing_mode)
            tr_prepped = prep.fit_transform(raw_train.loc[tr_mask].copy())
            va_prepped = prep.transform(raw_train.loc[va_mask].copy())
            tr_feat = make_features(tr_prepped, feature_config=feature_config)
            va_feat = make_features(va_prepped, feature_config=feature_config)
            X_tr = feature_matrix(tr_feat, feature_config=feature_config)
            X_va = feature_matrix(va_feat, feature_config=feature_config)

        y_tr = y_train_target[tr_mask]
        y_va_es = y_train_target[va_mask]
        model = build_model(random_state=RANDOM_SEED + f_idx, objective=objective, **model_params)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va_es)], verbose=False)
        oof_raw[va_mask] = model.predict(X_va)
        fold_ids[va_mask] = f_idx
        best_iters.append(int(model.best_iteration))

    assert not np.isnan(oof_raw).any(), "Incomplete OOF predictions"
    metrics = evaluate_oof_predictions(labeled, y_uncapped, oof_raw, fold_ids, trunc_indices, rul_cap)
    return {
        "feature_config": feature_config,
        "feature_count": len(cols),
        "preprocessing_mode": preprocessing_mode,
        "rul_cap": rul_cap,
        "objective": objective,
        "model_params": model_params,
        "best_iterations": best_iters,
        "median_best_iteration": int(np.median(best_iters)),
        "duration_seconds": round(time.perf_counter() - t0, 3),
        "metrics": metrics,
    }


def main() -> None:
    raw_train = load_cmapss(DATA_DIR / "train_FD001.txt")
    engine_ids = np.sort(raw_train["engine_id"].unique())
    folds = engine_kfold_splits(engine_ids, n_splits=5, random_state=RANDOM_SEED)
    trunc_indices = build_truncation_indices(raw_train, n_cuts=10, seed=RANDOM_SEED)
    cache: dict[tuple[str, str], pd.DataFrame] = {}

    stage1_results = []

    # 1. Feature ablation (at cap=125 with REGULARIZED_PARAMS and BASELINE_PARAMS)
    feature_candidates = [
        "baseline",
        "multiscale",
        "multiscale_ema",
        "multiscale_degradation",
        "multiscale_ema_degradation",
        "multiscale_degradation_no_cycle",
        "multiscale_ema_degradation_no_cycle",
    ]
    print("=== STAGE 1A: Feature Ablation (5-fold CV, cap=125, regularized) ===")
    for fc in feature_candidates:
        res = run_cv_experiment(
            raw_train,
            feature_config=fc,
            preprocessing_mode="raw",
            rul_cap=125,
            model_params=dict(REGULARIZED_PARAMS),
            folds=folds,
            trunc_indices=trunc_indices,
            cached_raw_features=cache,
        )
        res["name"] = f"feat_{fc}_cap125_reg"
        stage1_results.append(res)
        m = res["metrics"]["final_cycle_partial_active_10cuts"]["clip_at_zero"]
        m1 = res["metrics"]["final_cycle_partial_active_1cut"]["clip_at_zero"]
        mf = res["metrics"]["final_cycle_partial_full_1cut"]["clip_at_zero"]
        print(
            f"  {res['name']:44s} ({res['feature_count']:3d}f) | "
            f"act10 rmse={m['rmse']:6.3f} mae={m['mae']:5.3f} nasa={m['nasa_score']:7.1f} over={m['overestimated_prediction_percentage']:4.1f}% | "
            f"act1 rmse={m1['rmse']:6.3f} | full1 rmse={mf['rmse']:6.3f} | {res['duration_seconds']:.1f}s"
        )

    # 2. Preprocessing ablation (raw vs RegimeNormalizer standard/minmax vs EMA-smoothed)
    print("\n=== STAGE 1B: Preprocessing Ablation (5-fold CV, cap=125, regularized) ===")
    prep_specs = [
        ("multiscale_ema_degradation", "regime_standard"),
        ("multiscale_ema_degradation", "regime_minmax"),
        ("multiscale_ema_degradation", "regime_ema15"),
        ("multiscale_ema_degradation", "raw_ema15"),
        ("baseline", "regime_standard"),
        ("baseline", "regime_ema15"),
    ]
    for fc, pm in prep_specs:
        res = run_cv_experiment(
            raw_train,
            feature_config=fc,
            preprocessing_mode=pm,
            rul_cap=125,
            model_params=dict(REGULARIZED_PARAMS),
            folds=folds,
            trunc_indices=trunc_indices,
            cached_raw_features=cache,
        )
        res["name"] = f"prep_{pm}_{fc}_cap125"
        stage1_results.append(res)
        m = res["metrics"]["final_cycle_partial_active_10cuts"]["clip_at_zero"]
        m1 = res["metrics"]["final_cycle_partial_active_1cut"]["clip_at_zero"]
        mf = res["metrics"]["final_cycle_partial_full_1cut"]["clip_at_zero"]
        print(
            f"  {res['name']:44s} ({res['feature_count']:3d}f) | "
            f"act10 rmse={m['rmse']:6.3f} mae={m['mae']:5.3f} nasa={m['nasa_score']:7.1f} over={m['overestimated_prediction_percentage']:4.1f}% | "
            f"act1 rmse={m1['rmse']:6.3f} | full1 rmse={mf['rmse']:6.3f} | {res['duration_seconds']:.1f}s"
        )

    # 3. RUL Cap ablation (100, 115, 125, 130, 135, 140, 150, None) on best feature set so far
    best_fc = min(
        [r for r in stage1_results if r["preprocessing_mode"] == "raw"],
        key=lambda r: r["metrics"]["final_cycle_partial_active_10cuts"]["clip_at_zero"]["rmse"],
    )["feature_config"]
    print(f"\n=== STAGE 1C: RUL Cap Ablation on {best_fc} (5-fold CV, regularized) ===")
    for cap in (100, 115, 125, 130, 135, 140, 150, None):
        res = run_cv_experiment(
            raw_train,
            feature_config=best_fc,
            preprocessing_mode="raw",
            rul_cap=cap,
            model_params=dict(REGULARIZED_PARAMS),
            folds=folds,
            trunc_indices=trunc_indices,
            cached_raw_features=cache,
        )
        res["name"] = f"cap_{cap}_{best_fc}_reg"
        stage1_results.append(res)
        m_z = res["metrics"]["final_cycle_partial_active_10cuts"]["clip_at_zero"]
        m_c = res["metrics"]["final_cycle_partial_active_10cuts"].get("clip_to_training_cap", m_z)
        m1 = res["metrics"]["final_cycle_partial_active_1cut"]["clip_at_zero"]
        mf = res["metrics"]["final_cycle_partial_full_1cut"]["clip_at_zero"]
        ac = res["metrics"]["all_cycles"]["clip_at_zero"]
        print(
            f"  cap={str(cap):4s} | act10(z) rmse={m_z['rmse']:6.3f} mae={m_z['mae']:5.3f} nasa={m_z['nasa_score']:7.1f} | "
            f"act10(cap) rmse={m_c['rmse']:6.3f} | act1 rmse={m1['rmse']:6.3f} | full1 rmse={mf['rmse']:6.3f} | all_cyc rmse={ac['rmse']:6.3f}"
        )

    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    out_path = STUDY_DIR / "stage1_ablation_results.json"
    out_path.write_text(json.dumps(stage1_results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Stage 1 results to {out_path}")


if __name__ == "__main__":
    main()
