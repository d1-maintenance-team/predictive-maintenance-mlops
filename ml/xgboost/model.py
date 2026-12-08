"""XGBoost model factory and persistence helpers."""
from pathlib import Path
import joblib
from xgboost import XGBRegressor

BASELINE_PARAMS = {
    "n_estimators": 800, "max_depth": 5, "learning_rate": 0.03,
    "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8,
    "reg_alpha": 0.0, "reg_lambda": 1.0, "early_stopping_rounds": 40,
}
REGULARIZED_PARAMS = {
    "n_estimators": 1500, "max_depth": 3, "learning_rate": 0.03,
    "min_child_weight": 5, "subsample": 0.75, "colsample_bytree": 0.7,
    "reg_alpha": 1.0, "reg_lambda": 5.0, "early_stopping_rounds": 50,
}


def build_model(random_state=42, n_estimators=None, **overrides):
    """Return a CPU XGBoost regressor with reproducible baseline defaults."""
    params = {"objective": "reg:squarederror", "tree_method": "hist", "eval_metric": "rmse", **BASELINE_PARAMS, **overrides}
    if n_estimators is not None:
        params["n_estimators"] = n_estimators
    return XGBRegressor(
        **params,
        n_jobs=-1,
        random_state=random_state,
    )

def save_artifacts(model, artifact_path, feature_columns):
    artifact_path = Path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(artifact_path))
    joblib.dump({"feature_columns": list(feature_columns)},
                artifact_path.with_name("xgboost_metadata.joblib"))

def load_model(artifact_path):
    model = XGBRegressor()
    model.load_model(str(artifact_path))
    return model
