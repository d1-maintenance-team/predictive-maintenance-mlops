"""Record the frozen study, register its candidate and verify the downloaded bundle."""
import json
import hashlib
from pathlib import Path
import mlflow
import numpy as np
from ml.common.labels import load_fd001_train
from ml.lstm.study import ROOT
from ml.lstm.candidate import StudyBundle


class CandidateModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.bundle = StudyBundle(context.artifacts["bundle"])

    def predict(self, context, model_input):
        return self.bundle.raw(model_input).clip(0,self.bundle.config["cap"])


def register():
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment("D1-FD001-LSTM-study")
    candidate = StudyBundle(ROOT)
    manifest = {}
    for path in [*ROOT.glob("*.pt"),ROOT/"result5.json",ROOT/"scaling.npz",
                 *Path("models/xgboost/final_ensemble").glob("*.*"),*Path("data").glob("*FD001.txt")]:
        manifest[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (ROOT/"hashes.json").write_text(json.dumps(manifest,indent=2))
    with mlflow.start_run(run_name="nested-lstm-fd001"):
        for i in range(6):
            trials = json.loads((ROOT/f"{i}.json").read_text())
            for idx,row in enumerate(trials):
                with mlflow.start_run(nested=True,run_name=f"pool-{i}-{idx}-{row['label']}"):
                    mlflow.log_params(row["config"])
                    mlflow.log_param("seed",row["seed"])
                    mlflow.log_metrics({k:row[k] for k in ("rmse","mae","nasa","bias","seconds","epochs")})
        mlflow.log_params(candidate.config)
        info = mlflow.pyfunc.log_model(name="model",python_model=CandidateModel(),
                                       artifacts={"bundle":str(ROOT.resolve())},
                                       registered_model_name="fd001_lstm_study")
        loaded = mlflow.pyfunc.load_model(info.model_uri)
        sample = load_fd001_train()
        sample = sample[(sample.engine_id<=2)&(sample.cycle<=100)]
        expected = candidate.raw(sample).clip(0,candidate.config["cap"])
        np.testing.assert_allclose(loaded.predict(sample),expected,atol=.001)
        print(info.model_uri)


if __name__ == "__main__":
    register()

