"""Rebuild the five-member comparator within each outer training pool."""
import json
import numpy as np
import pandas as pd
from ml.common.cmapss import load_cmapss, add_rul_labels
from ml.lstm.study import ROOT, scores, penalty
from ml.xgboost.final_train import FINAL_CONFIG
from ml.xgboost.model import build_model
from ml.xgboost.train import engine_kfold_splits
from ml.xgboost.preprocessing import XGBoostPreprocessor
from ml.xgboost.features import make_features, feature_matrix


def comparator():
    data = load_cmapss("data/train_FD001.txt")
    target = add_rul_labels(data,cap=130).RUL
    name = FINAL_CONFIG["feature_config"]
    for fold,(pool,external) in enumerate(engine_kfold_splits(data.engine_id.unique())):
        path = ROOT/f"xgb{fold}.csv"
        if path.exists():
            continue
        rows = data.engine_id.isin(external)
        outputs = []
        for seed,(train,val) in enumerate(engine_kfold_splits(pool)):
            prep = XGBoostPreprocessor(mode=FINAL_CONFIG["preprocessing_mode"])
            active = data.engine_id.isin(train)
            held = data.engine_id.isin(val)
            def matrix(frame):
                return feature_matrix(make_features(frame,name),name)
            x = matrix(prep.fit_transform(data.loc[active].copy()))
            v = matrix(prep.transform(data.loc[held].copy()))
            model = build_model(random_state=42+seed,**FINAL_CONFIG["model_params"])
            model.set_params(n_jobs=2)
            model.fit(x,target[active],eval_set=[(v,target[held])],verbose=False)
            outputs.append(model.predict(matrix(prep.transform(data.loc[rows].copy()))))
        out = data.loc[rows,["engine_id","cycle"]].copy()
        out["xgb"] = np.mean(outputs,axis=0).clip(0,130)
        out.to_csv(path)
        print("Completed comparator fold",fold,flush=True)


def report():
    import matplotlib.pyplot as plt
    def collect(prefix):
        return pd.concat([pd.read_csv(ROOT/f"{prefix}{i}.csv",index_col=0) for i in range(5)]).sort_index()
    df = collect("outer")
    xgb = collect("xgb")
    pd.testing.assert_frame_equal(df[["engine_id","cycle"]],xgb[["engine_id","cycle"]])
    df["xgb"] = xgb.xgb
    cuts = json.loads((ROOT/"manifest.json").read_text())["cuts"]
    active = df.loc[cuts["active_multi"]].copy()
    summary = []
    for key,part in [(k,df.loc[v]) for k,v in cuts.items()] + list(active.groupby(
            pd.cut(active.RUL_uncapped,[-1,30,90,np.inf]),observed=True)):
        for model in ("lstm","xgb"):
            summary.append(dict(slice=str(key),model=model,
                                **scores(part[model].values,part.RUL_uncapped.values)))
    rng = np.random.default_rng(42)
    samples = rng.integers(0,100,(5000,100))
    draws = {}
    for model in ("lstm","xgb"):
        error = active[model]-active.RUL_uncapped
        active[model+"_cost"] = penalty(error)
        active[model+"_sq"] = error**2
        means = active.groupby("engine_id")[[model+"_cost",model+"_sq"]].mean()
        draws[model] = means.values[samples].mean(axis=1)
        draws[model][:,1] = np.sqrt(draws[model][:,1])
    ci = np.quantile(draws["lstm"]-draws["xgb"],[.025,.975],axis=0)
    pd.DataFrame(ci,columns=["NASA_mean_delta","RMSE_delta"]).to_csv(ROOT/"intervals.csv")
    pd.DataFrame(summary).to_csv(ROOT/"metrics.csv",index=False)
    active.to_csv(ROOT/"paired.csv")
    fig,axes = plt.subplots(3,1,figsize=(10,10),layout="constrained")
    for model,color in [("lstm","black"),("xgb","gray")]:
        active.groupby("engine_id")[model+"_cost"].mean().plot(ax=axes[0],label=model,color=color)
        (active[model]-active.RUL_uncapped).groupby(active.RUL_uncapped//10*10).mean().plot(
            ax=axes[1],label=model,color=color)
        curve = df[df.engine_id==1]
        axes[2].plot(curve.cycle,curve[model],label=model,color=color)
    axes[2].plot(curve.cycle,curve.RUL_uncapped,"--",label="Truth")
    for ax,label in zip(axes,["Mean NASA penalty by engine","Signed error by remaining cycles","Engine 1 · RUL by cycle"]):
        ax.set_title(label)
        ax.legend()
    fig.savefig(ROOT/"comparison.png")


if __name__ == "__main__":
    comparator()
    if (ROOT/"outer4.csv").exists():
        report()

