"""Load a frozen CPU study candidate for online or batch scoring."""
import json
from pathlib import Path

import numpy as np
import torch
from ml.lstm.study import create_model, signals, windows


class StudyBundle:
    def __init__(self, artifact_dir):
        self.artifact_dir = Path(artifact_dir)
        self.source = str(self.artifact_dir)
        result = json.loads((self.artifact_dir / "result5.json").read_text())
        self.config = dict(result["config"], model_type="lstm_study",
                           window_size=result["config"]["window"], rul_cap=result["config"]["cap"])
        self.shift = result["shift"]
        with np.load(self.artifact_dir / "scaling.npz") as params:
            self.center = params["center"]
            self.scale = params["scale"]
        self.models = []
        for seed in result["seeds"]:
            model = create_model(self.config, len(self.center))
            model.load_state_dict(torch.load(self.artifact_dir / f"{seed}.pt", weights_only=True,
                                             map_location="cpu"))
            self.models.append(model.eval())

    @torch.inference_mode()
    def raw(self, frame):
        ordered = frame.sort_values(["engine_id","cycle"]).reset_index(drop=True)
        values = signals(ordered,self.config["inputs"]).to_numpy()
        values = torch.tensor((values-self.center)/self.scale,dtype=torch.float32)
        groups = ordered.groupby("engine_id")
        lengths = groups.cumcount().to_numpy()+1
        ends = groups.tail(1).index.to_numpy()
        seq = windows(values,lengths,ends,self.config["window"])
        age = torch.tensor(ordered.cycle.to_numpy()[ends]/200,dtype=torch.float32)
        return np.mean([m(seq,age).numpy()*100 for m in self.models],axis=0)+self.shift

    def predict_from_dataframe(self, frame):
        if frame.engine_id.nunique() != 1:
            raise ValueError("Expected one engine")
        return float(self.raw(frame).clip(0,self.config["cap"])[0])

