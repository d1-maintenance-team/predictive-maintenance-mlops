"""Train-only CPU study. Run with python -m ml.lstm.study."""
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from ml.common.labels import load_fd001_train, USEFUL_SENSORS
from ml.xgboost.train import engine_kfold_splits
from ml.xgboost.study import build_truncation_indices
from ml.lstm.model import RUL_LSTM

ROOT = Path("artifacts/lstm_study")
BASE = dict(width=32, window=40, conv=False, bi=False, dropout=.2,
            lr=.0007, weight=1.25, cap=125, inputs="raw", balanced=False,
            age=False, pooling="terminal")


def signals(frame, inputs):
    raw = frame[USEFUL_SENSORS].astype(float)
    groups = raw.groupby(frame.engine_id)
    def smooth(span):
        return groups.ewm(span=span, adjust=False).mean().droplevel(0).reindex(raw.index)

    if inputs == "ema":
        return pd.concat([smooth(k) for k in (3, 10, 25)], axis=1)
    if inputs == "delta":
        return pd.concat([raw, smooth(3) - smooth(25)], axis=1)
    if inputs == "initial":
        return pd.concat([raw, raw - groups.transform("first")], axis=1)
    return raw


def windows(values, cycles, ends, width):
    offsets = np.arange(1 - width, 1)
    return values[ends[:, None] + np.maximum(offsets, 1 - cycles[ends, None])]


def create_model(cfg, features):
    return RUL_LSTM(features, cfg["width"], 1, cfg["dropout"], cfg["bi"],
                    cfg["conv"], pooling=cfg["pooling"], age=cfg["age"])


def penalty(error):
    return np.expm1(np.where(error > 0, error / 10, -error / 13))


def scores(pred, truth):
    err = np.asarray(pred, dtype=float) - truth
    return dict(rmse=float(np.sqrt(np.mean(err**2))), nasa=float(penalty(err).mean()),
                mae=float(np.abs(err).mean()), bias=float(err.mean()))


def select(rows):
    limit = min(row["rmse"] for row in rows) * 1.01
    return min((r for r in rows if r["rmse"] <= limit), key=lambda r: r["nasa"])


def fit(data, features, train, valid, cfg, seed, epochs=8, refit=False):
    start = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cycles = data.cycle.to_numpy(dtype=int)
    truth = data.RUL_uncapped.to_numpy(dtype=float)
    ids = data.engine_id.to_numpy()
    train_rows = np.flatnonzero(np.isin(ids, train))
    raw = features[cfg["inputs"]]
    center = raw[train_rows].mean(0)
    scale = raw[train_rows].std(0).clip(1e-6)
    values = torch.tensor((raw-center)/scale, dtype=torch.float32)
    model = create_model(cfg, values.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.0005)
    target = torch.tensor(truth.clip(max=cfg["cap"])/100, dtype=torch.float32)
    weights = None
    if cfg["balanced"]:
        weights = 1 / np.bincount(ids)[ids[train_rows]]
        weights /= weights.sum()

    def forward(indices):
        x = windows(values, cycles, indices, cfg["window"])
        age = torch.tensor(cycles[indices]/200, dtype=torch.float32)
        return model(x, age)

    history = []
    for epoch in range(1, epochs+1):
        model.train()
        for batch in rng.choice(train_rows, size=(48, 64), p=weights):
            error = forward(batch) - target[batch]
            loss = (error.square() * torch.where(error > 0, cfg["weight"], 1.)).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        if refit:
            continue
        model.eval()
        with torch.no_grad():
            pred = (100 * forward(valid).numpy()).clip(0, cfg["cap"])
        history.append(dict(epoch=epoch, pred=pred, **scores(pred, truth[valid])))
    if refit:
        return model.eval(), center, scale
    best = select(history)
    best["seconds"] = time.perf_counter()-start
    return best


def study(data, features, pool, name):
    trials = []
    splits = engine_kfold_splits(pool, 3)
    active = build_truncation_indices(data)["active_multi"]
    folds = [(train, active[data.engine_id.iloc[active].isin(val).to_numpy()]) for train,val in splits]
    def trial(label, cfg, seed=42):
        results = [fit(data, features, train, val, cfg, seed) for train,val in folds]
        pred = np.concatenate([r["pred"] for r in results])
        indices = np.concatenate([v for _,v in folds])
        truth = data.RUL_uncapped.to_numpy(dtype=float)[indices]
        row = dict(label=label, config=cfg, seed=seed, **scores(pred,truth),
                   seconds=sum(r["seconds"] for r in results),
                   epochs=int(np.median([r["epoch"] for r in results])))
        trials.append(row)
        print(name, label, round(row["rmse"],2), round(row["seconds"],1), flush=True)
        (ROOT/f"{name}.json").write_text(json.dumps(trials, indent=2))
        return pred, truth

    trial("E0", dict(BASE, inputs="ema", width=64, conv=True, bi=True, pooling="legacy"))
    trial("E1", BASE)
    for label, variants in [
        ("E1", [dict(inputs="delta"),dict(inputs="ema")]),
        ("E2", [dict(age=True),dict(inputs="initial")]),
        ("E3", [dict(window=w) for w in (20,40,60)]),
        ("E4", [dict(width=64),dict(conv=True),dict(bi=True),dict(pooling="attention")]),
        ("E5", [dict(balanced=True)]),
        ("E6", [dict(cap=130),dict(cap=1000),dict(weight=1.),dict(weight=1.5)]),
        ("E7", [dict(dropout=d,lr=l) for d in (.1,.3) for l in (.0003,.0007)])]:
        base = select(trials)["config"]
        for variant in variants:
            cfg = dict(base, **variant)
            if not any(t["config"] == cfg for t in trials):
                trial(label,cfg)
    winner = select(trials)
    seeds = [42,73,101]
    preds = []
    for seed in seeds:
        pred,truth = trial("E8",winner["config"],seed)
        preds.append(pred)
    options = []
    for count in (1,3):
        for shift in range(-5,4):
            estimate = (np.mean(preds[:count],axis=0)+shift).clip(0,winner["config"]["cap"])
            options.append(dict(seeds=seeds[:count],shift=shift,**scores(estimate,truth)))
    return dict(winner, **select(options))


def main():
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True,parents=True)
    data = load_fd001_train().sort_values(["engine_id","cycle"]).reset_index(drop=True)
    features = {k:signals(data,k).to_numpy() for k in ("raw","delta","initial","ema")}
    ids = data.engine_id.unique()
    cuts = build_truncation_indices(data)
    cuts["startup"] = data.index[data.cycle.isin([1,10,39,40,41])].to_numpy()
    folds = engine_kfold_splits(ids)
    manifest = dict(sha256=hashlib.sha256(Path("data/train_FD001.txt").read_bytes()).hexdigest(),
                    folds=[v.tolist() for _,v in folds], cuts={k:v.tolist() for k,v in cuts.items()})
    (ROOT/"manifest.json").write_text(json.dumps(manifest))
    for name,(train,val) in enumerate(folds+[(ids,[])]):
        path = ROOT/f"result{name}.json"
        if path.exists():
            continue
        winner = study(data,features,train,name)
        cfg = winner["config"]
        predictions = []
        rows = np.flatnonzero(data.engine_id.isin(val))
        for seed in winner["seeds"]:
            model,center,scale = fit(data,features,train,None,cfg,seed,winner["epochs"],True)
            if len(rows):
                values = torch.tensor((features[cfg["inputs"]]-center)/scale,dtype=torch.float32)
                cycles = data.cycle.to_numpy()
                with torch.no_grad():
                    pred = [model(windows(values,cycles,b,cfg["window"]),
                                  torch.tensor(cycles[b]/200,dtype=torch.float32)).numpy()*100
                            for b in np.array_split(rows,20)]
                predictions.append(np.concatenate(pred))
            else:
                torch.save(model.state_dict(),ROOT/f"{seed}.pt")
                np.savez(ROOT/"scaling.npz",center=center,scale=scale)
        if len(rows):
            out = data.loc[rows,["engine_id","cycle","RUL_uncapped"]].copy()
            out["lstm"] = (np.mean(predictions,axis=0)+winner["shift"]).clip(0,cfg["cap"])
            out.to_csv(ROOT/f"outer{name}.csv")
        path.write_text(json.dumps(winner,indent=2))


if __name__ == "__main__":
    main()

