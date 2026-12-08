"""Reproducible FD001 XGBoost holdout and engine-fold experiments."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

from .features import FEATURE_CONFIGS, feature_matrix, load_cmapss, make_features
from .model import BASELINE_PARAMS, REGULARIZED_PARAMS, build_model
from ml.common.cmapss import add_rul_labels
from ml.common.splitting import split_engine_ids

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
EXPERIMENT_DIR = ROOT / "models" / "xgboost" / "experiments"
SPLIT_PATH = DATA_DIR / "splits" / "fd001_seed42.json"
RANDOM_SEED = 42
CAPS = (100, 125, 150)
EXPERIMENTS = {
    "E0": ("baseline", "baseline"),
    "E1": ("multiscale", "baseline"),
    "E2": ("multiscale_ema", "baseline"),
    "E3": ("multiscale_ema", "regularized"),
    "E4": ("multiscale_ema", "regularized"),
}


def regression_metrics(y_true, y_pred):
    """Metrics for a single explicit prediction clipping policy."""
    actual = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    error = pred - actual
    over = error > 0
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, pred))),
        "mae": float(mean_absolute_error(actual, pred)),
        "mean_signed_error": float(np.mean(error)),
        "signed_error_convention": "prediction - actual_RUL; positive means overestimation",
        "overestimated_prediction_count": int(over.sum()),
        "overestimated_prediction_percentage": float(100 * over.mean()) if len(over) else 0.0,
        "maximum_overestimation": float(np.max(error[over])) if over.any() else 0.0,
        "nasa_score": float(np.sum(np.where(error < 0, np.expm1(-error / 13.0), np.expm1(error / 10.0)))),
    }


def _metrics_for_protocols(actual, raw_pred):
    """Report unclipped, nonnegative-clipped, and cap-clipped outputs separately."""
    return {
        "unclipped": regression_metrics(actual, raw_pred),
        "clip_at_zero": regression_metrics(actual, np.maximum(raw_pred, 0)),
    }


def _load_data():
    train_path = DATA_DIR / "train_FD001.txt"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing training data: {train_path}")
    return load_cmapss(train_path)


def _model_params(model_config: str):
    return dict(BASELINE_PARAMS if model_config == "baseline" else REGULARIZED_PARAMS)


def engine_kfold_splits(engine_ids, n_splits: int = 5, random_state: int = RANDOM_SEED):
    """Return disjoint engine-ID folds and verify exact validation coverage."""
    ids = np.asarray(sorted(set(int(value) for value in engine_ids)), dtype=np.int64)
    if len(ids) < n_splits:
        raise ValueError(f"Need at least {n_splits} engines for {n_splits}-fold CV")
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = [(ids[tr], ids[va]) for tr, va in splitter.split(ids)]
    val_ids = [int(engine_id) for _, validation in folds for engine_id in validation]
    if len(val_ids) != len(set(val_ids)) or set(val_ids) != set(ids.tolist()):
        raise AssertionError("Each engine must occur in exactly one validation fold")
    if any(not set(train).isdisjoint(validation) for train, validation in folds):
        raise AssertionError("Train/validation engine overlap across fold")
    return folds


def _fit_one(train_frame, val_frame, cap, feature_config, model_config, seed):
    train_labeled = add_rul_labels(train_frame, cap=None)
    val_labeled = add_rul_labels(val_frame, cap=None)
    y_train = train_labeled["RUL"].clip(upper=cap).to_numpy(dtype=np.float32)
    y_val_uncapped = val_labeled["RUL"].to_numpy(dtype=np.float32)
    y_val_es = val_labeled["RUL"].clip(upper=cap).to_numpy(dtype=np.float32)
    X_train = feature_matrix(train_labeled, feature_config)
    X_val = feature_matrix(val_labeled, feature_config)
    model = build_model(random_state=seed, **_model_params(model_config))
    model.fit(X_train, y_train, eval_set=[(X_val, y_val_es)], verbose=False)
    return model, X_val, y_val_uncapped, model.best_iteration


def _validation_result(frame, positions, actual, raw_pred, cap):
    selected = frame.iloc[positions].reset_index(drop=True)
    actual = np.asarray(actual)
    raw_pred = np.asarray(raw_pred)
    last_pos = selected.groupby("engine_id", sort=True)["cycle"].idxmax().to_numpy()
    def variants(y, pred):
        return {
            "unclipped": regression_metrics(y, pred),
            "clip_at_zero": regression_metrics(y, np.maximum(pred, 0)),
            "clip_to_training_cap": regression_metrics(y, np.clip(pred, 0, cap)),
        }
    return {
        "all_cycles": variants(actual, raw_pred),
        "final_cycle_per_engine": variants(actual[last_pos], raw_pred[last_pos]),
        "prediction_clipping_note": "All policies are reported separately. Cap clipping changes predictions above the training target cap and is not silently used for selection.",
    }


def _log_mlflow(result, model, feature_importance, mlflow_uri, bundle_path, predictions_path, plot_path):
    import mlflow
    import mlflow.xgboost
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("D1-FD001-RUL")
    with mlflow.start_run(run_name=f"xgboost_{result['experiment_id']}_cap{result['rul_cap']}"):
        mlflow.log_params({
            "experiment_id": result["experiment_id"], "feature_config": result["feature_config"],
            "model_config": result["model_config"], "rul_cap": result["rul_cap"],
            "seed": result["random_seed"], "cv_folds": result["cv_folds"],
            "feature_count": result["feature_count"],
        })
        mlflow.log_metric("training_duration_seconds", result["training_duration_seconds"])
        metrics = result["validation_metrics"]["all_cycles"]["clip_at_zero"]
        mlflow.log_metrics({f"val_{key}": value for key, value in metrics.items() if isinstance(value, (int, float))})
        mlflow.log_dict(feature_importance, "feature_importance.json")
        mlflow.log_dict(result, "experiment_results.json")
        mlflow.log_artifacts(str(bundle_path), artifact_path="model_bundle")
        mlflow.log_artifact(str(predictions_path), artifact_path="validation")
        mlflow.log_artifact(str(plot_path), artifact_path="plots")
        mlflow.xgboost.log_model(model, artifact_path="last_fold_training_model")


def run_experiment(experiment_id: str, cap: int, mlflow_uri: str | None = None):
    if experiment_id not in EXPERIMENTS or cap not in CAPS:
        raise ValueError(f"Choose experiment from {tuple(EXPERIMENTS)} and cap from {CAPS}")
    feature_config, model_config = EXPERIMENTS[experiment_id]
    raw = _load_data()
    featured = make_features(raw, feature_config)
    engine_ids = np.sort(featured.engine_id.unique())
    cv_folds = 5 if experiment_id == "E4" else 1
    fold_defs = []
    if cv_folds == 1:
        tr_ids, va_ids = split_engine_ids(engine_ids, validation_fraction=0.2, random_state=RANDOM_SEED, split_path=SPLIT_PATH)
        fold_defs.append((np.asarray(tr_ids), np.asarray(va_ids)))
    else:
        fold_defs.extend(engine_kfold_splits(engine_ids, n_splits=5, random_state=RANDOM_SEED))

    start = time.perf_counter()
    oof_predictions = np.full(len(featured), np.nan, dtype=np.float64)
    oof_actual = np.full(len(featured), np.nan, dtype=np.float64)
    fold_metadata = []
    models = []
    model = None
    for fold_idx, (train_ids, val_ids) in enumerate(fold_defs):
        train_mask = featured.engine_id.isin(train_ids).to_numpy()
        val_mask = featured.engine_id.isin(val_ids).to_numpy()
        if not set(train_ids).isdisjoint(set(val_ids)):
            raise AssertionError("Engine leakage: training and validation engines overlap")
        train_frame = featured.loc[train_mask].copy()
        val_frame = featured.loc[val_mask].copy()
        model, X_val, actual, best_iteration = _fit_one(
            train_frame, val_frame, cap, feature_config, model_config, RANDOM_SEED + fold_idx
        )
        predictions = model.predict(X_val)
        global_indices = np.flatnonzero(val_mask)
        oof_predictions[global_indices] = predictions
        oof_actual[global_indices] = actual
        fold_metadata.append({
            "fold": fold_idx, "train_engine_ids": [int(x) for x in train_ids],
            "validation_engine_ids": [int(x) for x in val_ids],
            "engine_ids_disjoint": True, "best_iteration": int(best_iteration),
        })
        models.append(model)
        if cv_folds == 5:
            fold_dir = EXPERIMENT_DIR / f"experiment_{experiment_id}_cap{cap}" / "folds"
            fold_dir.mkdir(parents=True, exist_ok=True)
            model.save_model(str(fold_dir / f"fold_{fold_idx}.json"))
            joblib.dump({"feature_config": feature_config, "feature_columns": list(FEATURE_CONFIGS[feature_config]), "rul_cap": cap, "fold": fold_idx}, fold_dir / f"fold_{fold_idx}_metadata.joblib")
    covered = ~np.isnan(oof_predictions)
    if cv_folds == 5 and (not covered.all() or np.isnan(oof_actual).any()):
        raise AssertionError("OOF prediction coverage incomplete")
    if cv_folds == 1 and not covered.any():
        raise AssertionError("No validation predictions were generated")
    duration = time.perf_counter() - start
    if cv_folds == 1:
        bundle_dir = EXPERIMENT_DIR / f"experiment_{experiment_id}_cap{cap}" / "model_bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        models[0].save_model(str(bundle_dir / "model.json"))
        joblib.dump({"feature_config": feature_config, "feature_columns": list(FEATURE_CONFIGS[feature_config]), "rul_cap": cap}, bundle_dir / "xgboost_metadata.joblib")
        model_bundle_path = bundle_dir / "model.json"
    else:
        model_bundle_path = EXPERIMENT_DIR / f"experiment_{experiment_id}_cap{cap}" / "folds"
    eval_frame = featured if cv_folds == 5 else featured.loc[covered].reset_index(drop=True)
    eval_actual = oof_actual[covered]
    eval_predictions = oof_predictions[covered]
    positions = np.arange(len(eval_frame))
    results = {
        "dataset": "NASA C-MAPSS FD001",
        "experiment_id": experiment_id,
        "feature_config": feature_config,
        "model_config": model_config,
        "model_parameters": _model_params(model_config),
        "model_bundle_path": str(model_bundle_path.relative_to(ROOT)).replace("\\", "/"),
        "rul_cap": cap,
        "random_seed": RANDOM_SEED,
        "cv_folds": cv_folds,
        "feature_count": len(FEATURE_CONFIGS[feature_config]),
        "feature_columns": FEATURE_CONFIGS[feature_config],
        "validation_metrics": _validation_result(eval_frame, positions, eval_actual, eval_predictions, cap),
        "best_iterations": [fold["best_iteration"] for fold in fold_metadata],
        "training_duration_seconds": round(duration, 4),
        "validation_split": {
            "method": "5-fold engine KFold OOF" if cv_folds == 5 else "80/20 engine split",
            "split_file": str(SPLIT_PATH.relative_to(ROOT)).replace("\\", "/") if cv_folds == 1 else None,
            "folds": fold_metadata,
        },
        "target_protocol": {
            "training_target": f"min(real_RUL, {cap})",
            "validation_ground_truth": "uncapped real_RUL",
            "early_stopping_target": f"min(real_RUL, {cap}) (internal objective only)",
        },
        "oof_predictions": "Out-of-fold engine predictions used for every validation row.",
    }
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    output = EXPERIMENT_DIR / f"experiment_{experiment_id}_cap{cap}.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    importance = _feature_importance(models, FEATURE_CONFIGS[feature_config])
    (EXPERIMENT_DIR / f"experiment_{experiment_id}_cap{cap}_feature_importance.json").write_text(
        json.dumps(importance, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame({
        "engine_id": eval_frame.engine_id.to_numpy(), "cycle": eval_frame.cycle.to_numpy(),
        "actual_rul_uncapped": eval_actual, "prediction_raw": eval_predictions,
        "prediction_clip_zero": np.maximum(eval_predictions, 0),
        "prediction_clip_cap": np.clip(eval_predictions, 0, cap),
    }).to_csv(EXPERIMENT_DIR / f"experiment_{experiment_id}_cap{cap}_validation_predictions.csv", index=False)
    predictions_path = EXPERIMENT_DIR / f"experiment_{experiment_id}_cap{cap}_validation_predictions.csv"
    plot_path = _save_validation_plot(eval_actual, eval_predictions, cap, output.with_suffix(".png"))
    if experiment_id == "E0":
        cap_metrics = results["validation_metrics"]["all_cycles"]["clip_at_zero"]
        cap_result = {
            "dataset": results["dataset"],
            "configuration": {"features": results["feature_count"], "rul_cap": cap},
            "validation_metrics_uncapped_all_cycles": cap_metrics,
            "best_iteration": results["best_iterations"][0],
            "training_duration_seconds": results["training_duration_seconds"],
            "feature_count": results["feature_count"],
            "feature_columns": results["feature_columns"],
            "random_seed": RANDOM_SEED,
            "validation_split": results["validation_split"],
        }
        (EXPERIMENT_DIR / f"uncapped_results_cap{cap}.json").write_text(json.dumps(cap_result, indent=2) + "\n", encoding="utf-8")
        _update_cap_comparison()
    if mlflow_uri:
        _log_mlflow(results, model, importance, mlflow_uri, Path(model_bundle_path), predictions_path, plot_path)
    print(json.dumps({"output": str(output), **results}, indent=2))
    return results


def _feature_importance(models, columns):
    totals = np.zeros(len(columns), dtype=np.float64)
    for model in models:
        values = model.feature_importances_
        totals[:min(len(totals), len(values))] += values[:len(totals)]
    totals /= max(len(models), 1)
    return {name: float(value) for name, value in sorted(zip(columns, totals), key=lambda row: row[1], reverse=True)}


def _save_validation_plot(actual, prediction, cap, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    actual = np.asarray(actual)
    pred = np.maximum(np.asarray(prediction), 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    limit = max(float(actual.max()), float(pred.max()), float(cap))
    axes[0].scatter(actual, pred, s=8, alpha=0.35)
    axes[0].plot([0, limit], [0, limit], "k--", linewidth=1)
    axes[0].set(xlabel="Uncapped actual RUL", ylabel="Prediction (clipped at zero)", title="Validation predictions")
    axes[1].hist(pred - actual, bins=40, color="#2563eb", alpha=0.8)
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set(xlabel="Prediction - actual RUL", ylabel="Count", title="Validation signed error")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _update_cap_comparison():
    paths = [EXPERIMENT_DIR / f"uncapped_results_cap{cap}.json" for cap in CAPS]
    present = [json.loads(p.read_text(encoding="utf-8")) for p in paths if p.exists()]
    summary = {
        "selection_rule": "Select the lowest uncapped validation RMSE under clip_at_zero; review uncapped MAE, signed error, and overestimation as safety criteria. Official test labels are excluded.",
        "results": [{"rul_cap": r["configuration"]["rul_cap"], "metrics": r["validation_metrics_uncapped_all_cycles"], "best_iteration": r["best_iteration"], "feature_count": r["feature_count"], "training_duration_seconds": r["training_duration_seconds"]} for r in sorted(present, key=lambda x: x["configuration"]["rul_cap"])],
        "completed_caps": sorted(r["configuration"]["rul_cap"] for r in present),
    }
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    (EXPERIMENT_DIR / "uncapped_cap_comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def run_cap_experiment(cap: int):
    """Compatibility entry point for the original E0 cap comparison."""
    return run_experiment("E0", cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="E0")
    parser.add_argument("--rul-cap", type=int, choices=CAPS, default=125)
    parser.add_argument("--mlflow-uri", default=None, help="Optional URI; logs to D1-FD001-RUL and registers challenger only")
    args = parser.parse_args()
    run_experiment(args.experiment, args.rul_cap, args.mlflow_uri)


if __name__ == "__main__":
    main()
