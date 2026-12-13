"""Exercise the real rolling buffer and HTTP payload against batch prefixes."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from fastapi.testclient import TestClient

from api import main
from ml.common.labels import load_fd001_train
from ml.lstm.predict import LSTMInferenceBundle
from ml.xgboost.predict import XGBoostInferenceBundle
from streaming.windowing import EngineRollingBuffer


def run(bundle, data):
    buffer = EngineRollingBuffer(window_size=40,ema_warmup=360,min_cycles_to_predict=1)
    main._bundle = bundle
    results = []
    with TestClient(main.app, raise_server_exceptions=True) as client:
        main._bundle = bundle
        for row in data.sort_values(["cycle","engine_id"]).to_dict("records"):
            update = buffer.add(row)
            if row["cycle"] not in (1,10,39,40,41,100):
                continue
            engine = row["engine_id"]
            prefix = data[(data.engine_id == engine) & (data.cycle <= row["cycle"])]
            expected = bundle.predict_from_dataframe(prefix)
            start = time.perf_counter()
            response = client.post("/predict",json=dict(engine_id=engine,cycle=row["cycle"],window=update.window))
            response.raise_for_status()
            elapsed = (time.perf_counter()-start)*1000
            served = response.json()["predicted_rul"]
            assert served == round(expected,2), (served,expected)
            results.append(dict(engine=engine,cycle=row["cycle"],raw=expected,served=served,ms=elapsed))
    return dict(samples=results,latency_ms=np.percentile([r["ms"] for r in results],[50,95]).tolist())


if __name__ == "__main__":
    torch.set_num_threads(2)
    train = load_fd001_train()
    data = train[(train.engine_id<=2)&(train.cycle<=100)]
    main.PREFER_MLFLOW = False
    bundles = {"xgb":XGBoostInferenceBundle(),"lstm":LSTMInferenceBundle()}
    root = Path("artifacts/lstm_study")
    if (root/"result5.json").exists():
        from ml.lstm.candidate import StudyBundle
        bundles["candidate"] = StudyBundle(root)
    report = {key:run(bundle,data) for key,bundle in bundles.items()}
    (root/"parity.json").write_text(json.dumps(report,indent=2))
    print({key:r["latency_ms"] for key,r in report.items()})

