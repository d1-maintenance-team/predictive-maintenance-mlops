"""Nested FD001 challenger search. Only training trajectories are read here."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from ml.common.cmapss import load_cmapss,add_rul_labels
from ml.lstm.study import scores,select
from ml.xgboost.final_train import FINAL_CONFIG
from ml.xgboost.features import feature_matrix,make_features,DEGRADATION_FEATURES
from ml.xgboost.preprocessing import XGBoostPreprocessor
from ml.xgboost.train import engine_kfold_splits
from ml.xgboost.model import build_model
from ml.xgboost.study import build_truncation_indices

ROOT = Path("artifacts/xgb_study")
FEATURES = FINAL_CONFIG["feature_config"]


def recipes():
    rng = np.random.default_rng(42)
    specs = [dict(mode="regime_ema15", drop="",cap=130,balanced=False,
                  params=FINAL_CONFIG["model_params"])]
    for change in [dict(mode="raw"),dict(drop="cycle"),dict(drop="settings"),
                   dict(drop="degradation"),dict(drop="long"),dict(cap=120),
                   dict(cap=None),dict(balanced=True)]:
        specs.append(dict(specs[0],**change))
    for _ in range(23):
        params = dict(n_estimators=500,early_stopping_rounds=50,
                      max_depth=int(rng.integers(2,6)),learning_rate=rng.uniform(.02,.08),
                      min_child_weight=rng.uniform(3,30),subsample=rng.uniform(.65,1),
                      colsample_bytree=rng.uniform(.65,1),reg_lambda=rng.uniform(1,30),
                      reg_alpha=rng.uniform(0,3))
        specs.append(dict(specs[0],params=params))
    return specs


def transform(prep,frame,fit=False):
    clean = prep.fit_transform(frame.copy()) if fit else prep.transform(frame.copy())
    matrix = feature_matrix(make_features(clean,FEATURES),FEATURES)
    matrix.index = frame.index
    return matrix


def subset(x,drop):
    names = {"cycle":["cycle"],"settings":["setting1","setting2","setting3"],
             "degradation":DEGRADATION_FEATURES,"long":[c for c in x if c.endswith("_30")],"":[]}
    return x.drop(columns=names[drop])


def search(data,truth,cuts,pool,external,number):
    specs = recipes()
    predictions = [[] for spec in specs]
    rounds = [[] for spec in specs]
    actual = []
    for fold,(train,val) in enumerate(engine_kfold_splits(pool,3)):
        a,b = data.engine_id.isin(train),data.engine_id.isin(val)
        cut = cuts[b.to_numpy()[cuts]]
        actual.extend(truth.iloc[cut])
        cache = {}
        for i,spec in enumerate(specs):
            mode = spec["mode"]
            if mode not in cache:
                prep = XGBoostPreprocessor(mode=mode)
                cache[mode] = transform(prep,data[a],True),transform(prep,data[b])
            x,v = [subset(frame,spec["drop"]) for frame in cache[mode]]
            target = truth.clip(upper=spec["cap"])
            model = build_model(random_state=42+fold,**spec["params"]).set_params(n_jobs=3)
            weights = None
            if spec["balanced"]:
                counts = data[a].groupby("engine_id").cycle.transform("size")
                weights = counts.mean()/counts
            model.fit(x,target[a],sample_weight=weights,eval_set=[(v,target[b])],verbose=False)
            predictions[i].extend(model.predict(v.loc[cut]))
            rounds[i].append(model.best_iteration+1)
        print(number,fold,"inner complete",flush=True)
    records = []
    for i,spec in enumerate(specs):
        for shift in range(-5,4):
            p = np.clip(np.array(predictions[i])+shift,0,spec["cap"])
            records.append(dict(index=i,shift=shift,trees=int(np.median(rounds[i])),
                                **scores(p,np.asarray(actual))))
    choice = select(records)
    spec = specs[choice["index"]]
    (ROOT/f"search{number}.json").write_text(json.dumps(dict(choice=choice,specs=specs,results=records)))
    a = data.engine_id.isin(pool)
    prep = XGBoostPreprocessor(mode=spec["mode"])
    x = subset(transform(prep,data[a],True),spec["drop"])
    params = dict(spec["params"],n_estimators=choice["trees"],early_stopping_rounds=None)
    target = truth.clip(upper=spec["cap"])
    counts = data[a].groupby("engine_id").cycle.transform("size")
    weights = counts.mean()/counts if spec["balanced"] else None
    models = []
    for seed in (42,73,101):
        model = build_model(random_state=seed,**params).set_params(n_jobs=3)
        model.fit(x,target[a],sample_weight=weights)
        models.append(model)
    if len(external):
        rows = data.engine_id.isin(external)
        v = subset(transform(prep,data[rows]),spec["drop"])
        result = data.loc[rows,["engine_id","cycle"]].copy()
        raw = np.array([model.predict(v) for model in models])
        for label,p in [("single",raw[0]),("ensemble",raw.mean(0))]:
            result[label] = np.clip(p+choice["shift"],0,spec["cap"])
        result.to_csv(ROOT/f"outer{number}.csv")
    else:
        joblib.dump((models,prep,spec,choice),ROOT/"frozen.joblib")


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    data = load_cmapss("data/train_FD001.txt")
    truth = add_rul_labels(data,cap=None).RUL
    cuts = build_truncation_indices(data)["active_multi"]
    ids = data.engine_id.unique()
    for i,(pool,external) in enumerate(engine_kfold_splits(ids)+[(ids,[])]):
        if not (ROOT/f"outer{i}.csv").exists():
            search(data,truth,cuts,pool,external,i)

