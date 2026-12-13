"""Verify the nested predictions and score the frozen three-seed XGBoost recipe once."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from evaluation.compare_models import metrics
from ml.common.cmapss import load_cmapss, add_rul_labels
from ml.lstm.study import penalty, scores
from ml.xgboost.challenger import ROOT, transform, subset
from ml.xgboost.study import build_truncation_indices


def validation():
    train = load_cmapss("data/train_FD001.txt")
    truth = add_rul_labels(train, cap=None).RUL
    folds = json.loads(Path("artifacts/lstm_study/manifest.json").read_text())["folds"]
    pieces = []
    for i, engines in enumerate(folds):
        candidate = pd.read_csv(ROOT / f"outer{i}.csv", index_col=0)
        reference = pd.read_csv(f"artifacts/lstm_study/xgb{i}.csv", index_col=0)
        expected = train.loc[train.engine_id.isin(engines), ["engine_id", "cycle"]]
        for table in (candidate, reference):
            pd.testing.assert_frame_equal(table[["engine_id","cycle"]], expected)
        candidate["champion"] = reference.xgb
        pieces.append(candidate)
    table = pd.concat(pieces, verify_integrity=True).sort_index()
    if not table.index.equals(train.index):
        raise ValueError("Incomplete outer coverage")
    table["truth"] = truth
    cuts = build_truncation_indices(train)
    result = {}
    for name, indices in cuts.items():
        rows = table.iloc[indices]
        result[name] = {key: scores(rows[key].values, rows.truth.values)
                        for key in ("champion","single","ensemble")}
    active = table.iloc[cuts["active_multi"]].copy()
    draws = np.random.default_rng(42).integers(0,100,(5000,100))
    samples = {}
    for key in ("champion","ensemble"):
        err = active[key] - active.truth
        active[key+"_cost"] = penalty(err)
        active[key+"_sq"] = err**2
        means = active.groupby("engine_id")[[key+"_cost",key+"_sq"]].mean()
        sample = means.values[draws].mean(axis=1)
        sample[:,1] = np.sqrt(sample[:,1])
        samples[key] = sample
    diff = samples["ensemble"] - samples["champion"]
    result["delta_nasa_mean_rmse_95"] = np.quantile(diff,[.025,.975],axis=0).tolist()
    active.to_csv(ROOT/"paired.csv",index=False)
    return result


def official():
    frozen = ROOT/"frozen.joblib"
    digest = hashlib.sha256(frozen.read_bytes()).hexdigest()
    predictions = ROOT/"official.csv"
    if predictions.exists():
        frame = pd.read_csv(predictions)
        if set(frame.digest) != {digest}:
            raise ValueError("Existing report belongs to a different frozen bundle")
    else:
        models, prep, spec, choice = joblib.load(frozen)
        data = load_cmapss("data/test_FD001.txt")
        ends = data.groupby("engine_id").tail(1)
        np.testing.assert_array_equal(ends.engine_id, np.arange(1,101))
        x = subset(transform(prep,data), spec["drop"]).loc[ends.index]
        raw = np.mean([m.predict(x) for m in models],axis=0)
        frame = ends[["engine_id","cycle"]].copy()
        frame["raw"] = raw
        frame["prediction"] = np.clip(raw+choice["shift"],0,spec["cap"])
        frame["truth"] = np.loadtxt("data/RUL_FD001.txt")
        frame["penalty"] = penalty(frame.prediction-frame.truth)
        frame["digest"] = digest
        frame.to_csv(predictions,index=False)
    return metrics(frame.truth,frame.prediction)


if __name__ == "__main__":
    summary = validation()
    summary["official"] = official()
    (ROOT/"metrics.json").write_text(json.dumps(summary,indent=2))
    print(summary["active_multi"], summary["official"])

