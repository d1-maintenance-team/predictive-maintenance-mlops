
"""Compare selected FD001 models on one final observation per official test engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from ml.common.labels import USEFUL_SENSORS, load_fd001
from ml.common.windowing import create_test_last_windows
from ml.xgboost.features import load_cmapss as load_xgb_cmapss
from ml.xgboost.predict import predict_frame

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_REFERENCES = {
    "published_zheng_2017": {
        "name": "Zheng et al. (2017) — LSTM",
        "citation": "S. Zheng, K. Ristovski, A. Farahat, C. Gupta, 'Long Short-Term Memory Network for Remaining Useful Life Estimation', IEEE ICPHM 2017 (DOI: 10.1109/ICPHM.2017.7998311, Tables III-IV pp. 6-7, cap=130 pp. 3-4; verified via web full-text excerpts, primary IEEE PDF unverified)",
        "rul_cap": 130,
        "rmse": 16.14,
        "mae": None,
        "nasa_score": 338.0,
        "overestimation_percentage": None,
        "protocol_note": "Official FD001 test (100 engines, last cycle); piecewise-linear training RUL cap=130; uncapped test truth.",
        "comparable": "Contextual (unverified against primary IEEE PDF; exact feature/clipping code unavailable)",
    },
    "published_li_2018": {
        "name": "Li et al. (2018) — Deep CNN",
        "citation": "X. Li, Q. Ding, J.-Q. Sun, 'Remaining useful life estimation in prognostics using deep convolution neural networks', Reliability Engineering & System Safety 172 (2018) 1-11 (DOI: 10.1016/j.ress.2017.11.021; verified via SciSpace/RePEc web summaries, primary Elsevier PDF unverified)",
        "rul_cap": 125,
        "rmse": 12.61,
        "mae": None,
        "nasa_score": 273.7,
        "overestimation_percentage": None,
        "protocol_note": "Official FD001 test (100 engines, window=30, 14 sensors); piecewise-linear R_early=125; 10-run average.",
        "comparable": "Contextual (unverified against primary Elsevier PDF; test-truth clipping not independently re-scored)",
    },
}
REFERENCE = PUBLISHED_REFERENCES["published_zheng_2017"]


def metrics(actual, prediction):
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    error = p - y
    score = np.sum(np.where(error < 0, np.expm1(-error / 13.0), np.expm1(error / 10.0)))
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "nasa_score": float(score),
        "mean_signed_error": float(error.mean()),
        "signed_error_convention": "prediction - actual_RUL; positive means overestimation",
        "overestimated_prediction_count": int(np.sum(error > 0)),
        "overestimation_percentage": float(np.mean(error > 0) * 100),
        "maximum_overestimation": float(error[error > 0].max()) if np.any(error > 0) else 0.0,
    }


def _lstm_predictions(artifact_dir: Path, test_df: pd.DataFrame) -> tuple[np.ndarray, float]:
    import torch
    from ml.common.windowing import create_test_last_windows
    from ml.lstm.predict import LSTMInferenceBundle

    bundle = LSTMInferenceBundle(artifact_dir=artifact_dir)
    predictions = []
    for model, normalizer in zip(bundle.models, bundle.normalizers):
        normalized = normalizer.transform(test_df, sensors=USEFUL_SENSORS)
        features = bundle.config.get("feature_cols", USEFUL_SENSORS)
        windows = create_test_last_windows(
            normalized, window_size=int(bundle.config.get("window_size", 40)), sensors=features
        )
        x = torch.tensor(windows, dtype=torch.float32, device=bundle.device)
        with torch.no_grad():
            predictions.append(model(x).detach().cpu().numpy().reshape(-1))
    return np.mean(predictions, axis=0), float(bundle.config.get("rul_cap", 125))


def compare(
    *,
    xgb_model: str | Path,
    lstm_artifacts: str | Path,
    output_dir: str | Path,
    include_reference: bool = True,
) -> dict:
    _, test_df, rul_df = load_fd001(data_dir=str(ROOT / "data"), rul_cap=125)
    xgb_test_df = load_xgb_cmapss(ROOT / "data" / "test_FD001.txt")
    actual = rul_df["RUL"].to_numpy(dtype=np.float64)  # official test truth is used only for final comparison
    engine_ids = np.sort(test_df.engine_id.unique()).astype(int)
    if len(actual) != len(engine_ids) or not np.array_equal(engine_ids, np.arange(1,101)):
        raise ValueError("Official RUL label count does not match test engines")
    predictions: dict[str, np.ndarray] = {}
    model_caps: dict[str, float] = {}
    xgb_frame = predict_frame(xgb_test_df, model_path=xgb_model)
    if not np.array_equal(xgb_frame.engine_id.to_numpy(dtype=int), engine_ids):
        raise ValueError("XGBoost final prediction engine order does not match official test labels")
    predictions["xgboost"] = xgb_frame["prediction_raw_ensemble"].to_numpy(dtype=np.float64)
    if pd.notna(xgb_frame["rul_cap"].iloc[0]):
        model_caps["xgboost"] = float(xgb_frame["rul_cap"].iloc[0])

    lstm_path = Path(lstm_artifacts)
    lstm_blocker = None
    try:
        if (lstm_path / "result5.json").exists():
            from ml.lstm.candidate import StudyBundle
            bundle = StudyBundle(lstm_path)
            predictions["lstm_study"] = bundle.raw(test_df)
            model_caps["lstm_study"] = bundle.config["cap"]
        elif not (lstm_path / "config.json").exists():
            raise FileNotFoundError(f"Missing required LSTM bundle file: {lstm_path / 'config.json'}")
        else:
            predictions["lstm_v6"], model_caps["lstm_v6"] = _lstm_predictions(lstm_path, test_df)
    except Exception as exc:
        lstm_blocker = f"{type(exc).__name__}: {exc}"

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_frame = pd.DataFrame({"engine_id": engine_ids, "actual_rul_uncapped": actual})
    pred_frame["cycle"] = test_df.groupby("engine_id").cycle.max().to_numpy()
    results = {}
    for name, raw in predictions.items():
        if len(raw) != len(actual):
            raise ValueError(f"{name} produced {len(raw)} predictions for {len(actual)} engines")
        pred_frame[f"{name}_prediction_raw"] = raw
        pred_frame[f"{name}_prediction_clip_zero"] = np.maximum(raw, 0)
        model_cap = model_caps.get(name)
        if model_cap is not None:
            pred_frame[f"{name}_prediction_clip_cap{model_cap:g}"] = np.clip(raw, 0, model_cap)
        error = np.clip(raw, 0, model_cap) - actual
        pred_frame[f"{name}_nasa"] = np.expm1(np.where(error > 0, error / 10, -error / 13))
        results[name] = {
            "raw": metrics(actual, raw),
            "clip_at_zero": metrics(actual, np.maximum(raw, 0)),
            "clip_to_model_cap": metrics(actual, np.clip(raw, 0, model_cap)) if model_cap is not None else None,
            "model_rul_cap": model_cap,
            "prediction_count": len(raw),
        }
    pred_csv = out / "per_engine_predictions.csv"
    pred_frame.to_csv(pred_csv, index=False)

    if predictions:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        lim = max(float(actual.max()), max(model_caps.values(), default=125.0))
        for name, raw in predictions.items():
            axes[0].scatter(actual, np.clip(raw, 0, model_caps.get(name, np.inf)), label=name, alpha=0.75)
        axes[0].plot([0, lim], [0, lim], "k--", linewidth=1)
        axes[0].set(xlabel="Actual RUL", ylabel="Predicted RUL (model-cap clip)", title="Final-cycle prediction vs actual")
        axes[0].legend()
        for name, raw in predictions.items():
            axes[1].hist(np.clip(raw, 0, model_caps.get(name, np.inf)) - actual, bins=20, alpha=0.5, label=name)
        axes[1].axvline(0, color="black", linestyle="--")
        axes[1].set(xlabel="Prediction - actual RUL", ylabel="Engine count", title="Final-cycle error distribution")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(out / "prediction_comparison.png", dpi=150)
        plt.close(fig)

    if include_reference:
        for ref_key, ref_val in PUBLISHED_REFERENCES.items():
            results[ref_key] = ref_val.copy()
    rows = []
    for name, result in results.items():
        if name in PUBLISHED_REFERENCES:
            rows.append({
                "model": result["name"],
                "rul_cap": result["rul_cap"],
                "rmse": result["rmse"],
                "mae": result["mae"],
                "nasa_score": result["nasa_score"],
                "overestimation_percentage": result["overestimation_percentage"],
                "protocol_note": f"{result['protocol_note']} [{result['citation']}]",
                "comparable": result["comparable"],
            })
        else:
            values = result.get("clip_to_model_cap") or result.get("clip_at_zero", result)
            cap = result.get("model_rul_cap")
            rows.append({
                "model": name,
                "rul_cap": int(cap) if cap is not None else "n/a",
                "rmse": values.get("rmse"),
                "mae": values.get("mae"),
                "nasa_score": values.get("nasa_score"),
                "overestimation_percentage": values.get("overestimation_percentage"),
                "protocol_note": f"Official FD001 test (100 engines, 1 final observation/engine); training RUL cap={int(cap) if cap is not None else 'n/a'}; uncapped official test truth; outputs clipped to [0, cap].",
                "comparable": "Yes (re-scored locally on identical official test truth)",
            })
    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison_table.csv", index=False)
    markdown = [
        "| Model | RUL Cap | RMSE | MAE | NASA Score | Overestimation % | Protocol & Citation | Comparable? |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        fmt = lambda value: "n/a" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)
        markdown.append(
            "| "
            + " | ".join(
                fmt(row[column])
                for column in (
                    "model",
                    "rul_cap",
                    "rmse",
                    "mae",
                    "nasa_score",
                    "overestimation_percentage",
                    "protocol_note",
                    "comparable",
                )
            )
            + " |"
        )
    (out / "comparison_table.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    report = {
        "dataset": "NASA C-MAPSS FD001",
        "engine_count": len(engine_ids),
        "evaluation_protocol": "Exactly one last observed row/window per official test engine; official uncapped labels unchanged; no model selection or tuning performed here.",
        "metrics": results,
        "lstm_artifact_blocker": lstm_blocker,
        "per_engine_predictions": str(pred_csv),
        "prediction_clipping": "raw, clip_at_zero, and clip_to_model_cap metrics are reported separately for project models",
        "reference_caveat": "Published reference is not directly comparable unless its preprocessing, test protocol, and output clipping match this evaluation.",
    }
    (out / "comparison.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(table.to_string(index=False))
    if lstm_blocker:
        print(f"LSTM not evaluated: {lstm_blocker}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xgb-model", default=str(ROOT / "models/xgboost/final_ensemble"))
    parser.add_argument("--lstm-artifacts", default=str(ROOT / "artifacts/lstm"))
    parser.add_argument("--output-dir", default=str(ROOT / "evaluation/results/model_comparison"))
    args = parser.parse_args()
    compare(xgb_model=args.xgb_model, lstm_artifacts=args.lstm_artifacts, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
