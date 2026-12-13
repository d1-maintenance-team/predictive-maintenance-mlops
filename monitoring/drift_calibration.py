"""Calibrate Evidently Wasserstein drift detector on training data and verify false-alarm / detection rates (R1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.cmapss import load_cmapss
from ml.common.labels import USEFUL_SENSORS
from monitoring.drift_detection import extract_evidently_decision
from simulator.replay_mqtt import DRIFT_SENSORS, make_sensor_offsets

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = ROOT / "data" / "train_FD001.txt"
DEFAULT_TEST = ROOT / "data" / "test_FD001.txt"
DEFAULT_REF_OUT = ROOT / "data" / "reference_live_like.csv"
DEFAULT_CAL_OUT = ROOT / "artifacts" / "drift" / "calibration.json"


def build_live_like_reference(
    train_df: pd.DataFrame,
    *,
    seed: int = 42,
    min_frac: float = 0.25,
    max_frac: float = 0.90,
    repeats: int = 1,
) -> pd.DataFrame:
    """Build a test-like truncated-prefix reference strictly from training engines.

    Live telemetry consists of engines observed from cycle 1 up to a partial cut before failure,
    rather than complete run-to-failure trajectories. Sampling truncated prefixes from training
    engines aligns the reference distribution with clean live replay windows without using test data.
    """
    rng = np.random.default_rng(seed)
    chunks: list[pd.DataFrame] = []
    for _ in range(repeats):
        for _, grp in train_df.groupby("engine_id", sort=True):
            grp = grp.sort_values("cycle")
            n = len(grp)
            cut = max(20, int(round(rng.uniform(min_frac, max_frac) * n)))
            chunks.append(grp.iloc[:cut][USEFUL_SENSORS])
    return pd.concat(chunks, ignore_index=True)


def _sample_engine_mix_window(
    df: pd.DataFrame,
    rng: np.random.Generator,
    *,
    n_engines: int = 8,
    truncate: bool = False,
    max_rows: int = 1000,
    offsets: dict[str, float] | None = None,
) -> pd.DataFrame:
    eids = np.sort(df["engine_id"].unique())
    chosen = rng.choice(eids, size=min(n_engines, len(eids)), replace=False)
    parts = []
    for eid in chosen:
        grp = df[df["engine_id"] == eid].sort_values("cycle")
        if truncate:
            cut = max(20, int(round(rng.uniform(0.25, 0.90) * len(grp))))
            grp = grp.iloc[:cut]
        parts.append(grp[USEFUL_SENSORS])
    win = pd.concat(parts, ignore_index=True)
    if len(win) > max_rows:
        win = win.tail(max_rows).reset_index(drop=True)
    if offsets:
        win = win.copy()
        for s, delta in offsets.items():
            if delta != 0.0 and s in win.columns:
                win[s] = win[s].astype(float) + delta
    return win


def _eval_evidently_wasserstein(
    reference: pd.DataFrame,
    live: pd.DataFrame,
    *,
    threshold: float,
    drift_share_threshold: float = 0.3,
) -> dict:
    from evidently import Dataset, Report
    from evidently.presets import DataDriftPreset

    report = Report([
        DataDriftPreset(
            columns=USEFUL_SENSORS,
            num_method="wasserstein",
            num_threshold=threshold,
            drift_share=drift_share_threshold,
        )
    ])
    snap = report.run(Dataset.from_pandas(live), Dataset.from_pandas(reference))
    return extract_evidently_decision(snap.dict(), drift_share_threshold=drift_share_threshold)


def run_calibration(
    train_path: Path = DEFAULT_TRAIN,
    test_path: Path = DEFAULT_TEST,
    ref_out: Path = DEFAULT_REF_OUT,
    cal_out: Path = DEFAULT_CAL_OUT,
    drift_share_threshold: float = 0.3,
    n_windows: int = 20,
    seed: int = 42,
) -> dict:
    train_df = load_cmapss(train_path)
    test_df = load_cmapss(test_path)

    # 1. Build live-like reference strictly from training engines
    ref_df = build_live_like_reference(train_df, seed=seed)
    ref_out.parent.mkdir(parents=True, exist_ok=True)
    ref_df.to_csv(ref_out, index=False)

    # 2. Tune Wasserstein threshold strictly on clean-vs-clean training windows (run Evidently once per window)
    rng_tr = np.random.default_rng(seed + 100)
    train_clean_windows = [
        _sample_engine_mix_window(train_df, rng_tr, n_engines=8, truncate=True)
        for _ in range(n_windows)
    ]
    train_ev_results = [
        _eval_evidently_wasserstein(ref_df, win, threshold=0.10, drift_share_threshold=drift_share_threshold)
        for win in train_clean_windows
    ]
    candidate_thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    tuning_curve = []
    chosen_threshold = candidate_thresholds[-1]
    for thr in candidate_thresholds:
        false_alarms = 0
        max_share = 0.0
        for ev in train_ev_results:
            n_dr = sum(
                1 for s in USEFUL_SENSORS
                if float(ev["per_sensor_evidently"].get(s, {}).get("score", 0.0)) >= thr
            )
            share = n_dr / len(USEFUL_SENSORS)
            if share >= drift_share_threshold:
                false_alarms += 1
            max_share = max(max_share, share)
        tuning_curve.append({
            "threshold": thr,
            "train_clean_false_alarms": false_alarms,
            "train_clean_windows": n_windows,
            "max_drifted_share": round(max_share, 4),
        })
        if false_alarms == 0 and chosen_threshold == candidate_thresholds[-1]:
            chosen_threshold = thr

    # 3. Evaluate Accept (a): 20 clean test replay windows of different engine mixes
    rng_te = np.random.default_rng(seed + 200)
    clean_test_results = []
    for idx in range(n_windows):
        win = _sample_engine_mix_window(test_df, rng_te, n_engines=8, truncate=False)
        ev = _eval_evidently_wasserstein(ref_df, win, threshold=chosen_threshold, drift_share_threshold=drift_share_threshold)
        clean_test_results.append({
            "window": idx + 1,
            "rows": len(win),
            "dataset_drift": ev["dataset_drift"],
            "n_drifted": ev["n_drifted"],
            "share": round(ev["drifted_feature_share"], 4),
            "drifted_features": ev["drifted_features"],
        })
    clean_false_alarms = sum(1 for r in clean_test_results if r["dataset_drift"])

    # 4. Evaluate Accept (b): 20 drifted (+2.5 sigma) test replay windows
    offsets = make_sensor_offsets(train_df, drift_sigma=2.5)
    rng_dr = np.random.default_rng(seed + 300)
    drifted_test_results = []
    for idx in range(n_windows):
        win = _sample_engine_mix_window(test_df, rng_dr, n_engines=8, truncate=False, offsets=offsets)
        ev = _eval_evidently_wasserstein(ref_df, win, threshold=chosen_threshold, drift_share_threshold=drift_share_threshold)
        drifted_test_results.append({
            "window": idx + 1,
            "rows": len(win),
            "dataset_drift": ev["dataset_drift"],
            "n_drifted": ev["n_drifted"],
            "share": round(ev["drifted_feature_share"], 4),
            "drifted_features": ev["drifted_features"],
        })
    drifted_detections = sum(1 for r in drifted_test_results if r["dataset_drift"])

    summary = {
        "method": "wasserstein",
        "chosen_threshold": chosen_threshold,
        "drift_share_threshold": drift_share_threshold,
        "reference_path": str(ref_out),
        "reference_rows": len(ref_df),
        "reference_recipe": "3x truncated-prefix sampling (uniform [0.25, 0.90] of engine life, min 20 cycles) strictly from data/train_FD001.txt",
        "drift_sensors": list(DRIFT_SENSORS),
        "drift_sigma": 2.5,
        "training_tuning_curve": tuning_curve,
        "accept_a_clean_test": {
            "windows": n_windows,
            "false_alarms": clean_false_alarms,
            "passed": clean_false_alarms <= 1,
            "details": clean_test_results,
        },
        "accept_b_drifted_test": {
            "windows": n_windows,
            "detections": drifted_detections,
            "passed": drifted_detections == n_windows,
            "details": drifted_test_results,
        },
    }
    cal_out.parent.mkdir(parents=True, exist_ok=True)
    cal_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--test", default=str(DEFAULT_TEST))
    parser.add_argument("--ref-out", default=str(DEFAULT_REF_OUT))
    parser.add_argument("--cal-out", default=str(DEFAULT_CAL_OUT))
    parser.add_argument("--windows", type=int, default=20)
    args = parser.parse_args()
    summary = run_calibration(
        train_path=Path(args.train),
        test_path=Path(args.test),
        ref_out=Path(args.ref_out),
        cal_out=Path(args.cal_out),
        n_windows=args.windows,
    )
    print(json.dumps({
        "method": summary["method"],
        "chosen_threshold": summary["chosen_threshold"],
        "reference_rows": summary["reference_rows"],
        "accept_a_false_alarms": f"{summary['accept_a_clean_test']['false_alarms']}/{summary['accept_a_clean_test']['windows']}",
        "accept_b_detections": f"{summary['accept_b_drifted_test']['detections']}/{summary['accept_b_drifted_test']['windows']}",
        "training_tuning_curve": summary["training_tuning_curve"],
    }, indent=2))


if __name__ == "__main__":
    main()
