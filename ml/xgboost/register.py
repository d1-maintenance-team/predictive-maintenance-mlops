"""Register a validation-selected XGBoost model bundle as an MLflow challenger."""

from __future__ import annotations

import argparse
from pathlib import Path


def register_selected(model_bundle: str | Path, tracking_uri: str, model_name: str = "fd001_xgboost"):
    import mlflow
    import mlflow.pyfunc

    bundle_path = Path(model_bundle).resolve()
    if not bundle_path.exists():
        raise FileNotFoundError(f"Selected model bundle does not exist: {bundle_path}")

    class XGBoostBundleModel(mlflow.pyfunc.PythonModel):
        def load_context(self, context):
            from ml.xgboost.predict import XGBoostInferenceBundle
            self.bundle = XGBoostInferenceBundle(context.artifacts["model_bundle"])

        def predict(self, context, model_input):
            if "engine_id" in model_input.columns:
                return [
                    self.bundle.predict_from_dataframe(group)
                    for _, group in model_input.groupby("engine_id", sort=True)
                ]
            return [self.bundle.predict_from_dataframe(model_input)]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("D1-FD001-RUL")
    with mlflow.start_run(run_name="selected_xgboost_challenger"):
        mlflow.log_param("registered_model_name", model_name)
        mlflow.log_param("selected_bundle", str(model_bundle))
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=XGBoostBundleModel(),
            artifacts={"model_bundle": str(bundle_path)},
            registered_model_name=model_name,
        )
    # This creates a candidate version only; it deliberately does not set a
    # production alias or change the existing LSTM champion.
    return info.model_uri


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_bundle", help="Path recorded in the selected experiment JSON")
    parser.add_argument("--tracking-uri", default="http://localhost:5000")
    parser.add_argument("--model-name", default="fd001_xgboost")
    args = parser.parse_args()
    print(register_selected(args.model_bundle, args.tracking_uri, args.model_name))


if __name__ == "__main__":
    main()
