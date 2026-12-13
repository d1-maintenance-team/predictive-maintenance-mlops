"""Compare clean and adapted LSTMs on held-out FD001 engines after Evidently detection."""
import json
import os
from pathlib import Path
import time

import mlflow
import numpy as np
import pandas as pd
import torch

def annotate(message):
    if not os.getenv("INFLUX_TOKEN"):
        return
    from influxdb_client import InfluxDBClient, Point
    from influxdb_client.client.write_api import SYNCHRONOUS
    with InfluxDBClient(url=os.environ["INFLUX_URL"], token=os.environ["INFLUX_TOKEN"],
                        org=os.environ["INFLUX_ORG"]) as client:
        client.write_api(write_options=SYNCHRONOUS).write(
            bucket=os.environ["INFLUX_BUCKET"],record=Point("maintenance_events").field("text",message))


from ml.common.labels import load_fd001_train, USEFUL_SENSORS
from ml.lstm.study import BASE, fit, scores, signals, windows
from ml.xgboost.study import build_truncation_indices
from monitoring import drift_detection
from monitoring.retrain_pipeline import DEFAULT_DRIFT_SENSORS


def demo():
    torch.set_num_threads(2)
    root = Path("artifacts/drift_demo")
    root.mkdir(parents=True,exist_ok=True)
    clean = load_fd001_train()
    train = clean[clean.engine_id <= 80].copy()
    held = clean[clean.engine_id > 80].copy()
    shifted = clean.copy()
    for sensor in DEFAULT_DRIFT_SENSORS:
        shifted[sensor] = clean[sensor]+2.5*train[sensor].std()
    reference = root/"reference.csv"
    train[USEFUL_SENSORS].sample(500,random_state=42).to_csv(reference,index=False)
    outcomes = {}
    for label,frame in [("clean",train),("shift",shifted[shifted.engine_id<=80])]:
        folder = root/label
        folder.mkdir(exist_ok=True)
        drift_detection.OUT_DIR = folder
        live = folder/"live.csv"
        frame[USEFUL_SENSORS].sample(500,random_state=73).to_csv(live,index=False)
        if label == "shift":
            annotate("Injection · cinq capteurs +2,5 σ")
        start = time.perf_counter()
        result = drift_detection.check_drift(reference,live,dry_run=True)
        outcomes[label] = dict(status=result["status"], sensors=result["drifted_features"],
                               seconds=time.perf_counter()-start)
    if outcomes["clean"]["status"] != "stable" or outcomes["shift"]["status"] != "drift_detected":
        raise RuntimeError(outcomes)
    annotate("Dérive détectée · entraînement du candidat")
    augmented = shifted[shifted.engine_id<=80].copy()
    augmented.engine_id += 100
    data = pd.concat([clean,augmented],ignore_index=True)
    cfg = dict(BASE,inputs="delta")
    cuts = build_truncation_indices(held)["active_multi"]
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI","http://localhost:5000"))
    mlflow.set_experiment("D1-FD001-drift")
    for label,pool in [("control",train.engine_id.unique()),("adapted",data.engine_id.unique())]:
        pool = pool[(pool<=80)|(pool>100)]
        arrays = {"delta":signals(data,"delta").to_numpy()}
        model,center,scale = fit(data,arrays,pool,None,cfg,42,epochs=8,refit=True)
        metrics = {}
        for scenario,frame in [("clean",clean),("shift",shifted)]:
            values = torch.tensor((signals(frame,"delta").to_numpy()-center)/scale,dtype=torch.float32)
            x = windows(values,frame.cycle.to_numpy(),cuts,cfg["window"])
            with torch.inference_mode():
                pred = model(x).numpy().clip(0,1.25)*100
            metrics[scenario] = scores(pred,frame.RUL_uncapped.to_numpy()[cuts])
        outcomes[label] = metrics
        with mlflow.start_run(run_name=label):
            mlflow.log_params(cfg)
            for scenario,values in metrics.items():
                mlflow.log_metrics({scenario+"_"+k:v for k,v in values.items()})
            torch.save(model.state_dict(),root/f"{label}.pt")
            np.savez(root/f"{label}.npz",center=center,scale=scale)
            mlflow.log_artifact(str(root/f"{label}.pt"))
            mlflow.log_artifact(str(root/f"{label}.npz"))
            mlflow.log_artifact(str(root/"shift"/"drift_report.html"))
    outcomes["eligible"] = all(outcomes["adapted"][s][m] < outcomes["control"][s][m]
                               for s in ("clean","shift") for m in ("rmse","nasa"))
    (root/"decision.json").write_text(json.dumps(outcomes,indent=2))
    annotate("Candidat admissible" if outcomes["eligible"] else "Candidat rejeté · modéle conservé")
    print(outcomes)


if __name__ == "__main__":
    demo()

