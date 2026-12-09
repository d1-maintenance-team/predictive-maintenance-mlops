"""Unit checks for causal features, target protocol, and engine fold boundaries."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.cmapss import RAW_COLUMNS, add_rul_labels
from ml.common.labels import USEFUL_SENSORS
from ml.xgboost.features import FEATURE_CONFIGS, feature_matrix, make_features
from ml.xgboost.model import build_model, save_artifacts
from ml.xgboost.predict import XGBoostInferenceBundle, predict_frame
from ml.xgboost.preprocessing import XGBoostPreprocessor
from ml.xgboost.train import engine_kfold_splits, regression_metrics


def frame_for(engine_cycles):
    rows = []
    for engine_id, cycles in engine_cycles:
        for cycle in cycles:
            rows.append([engine_id, cycle, 0.1, 0.2, 100.0] + [float(engine_id * 10 + cycle + i) for i in range(1, 22)])
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


class XGBoostExperimentTests(unittest.TestCase):
    def test_baseline_is_18_features_and_shared_sensors(self):
        self.assertEqual(len(FEATURE_CONFIGS["baseline"]), 18)
        self.assertEqual(FEATURE_CONFIGS["baseline"][4:], USEFUL_SENSORS)

    def test_multiscale_features_are_causal_and_engine_isolated(self):
        short = frame_for([(1, range(1, 4)), (2, range(1, 4))])
        extended = frame_for([(1, range(1, 5)), (2, range(1, 5))])
        a = make_features(short, "multiscale_ema")
        b = make_features(extended, "multiscale_ema")
        cols = FEATURE_CONFIGS["multiscale_ema"]
        pd.testing.assert_frame_equal(a[cols], b[b.cycle <= 3][cols].reset_index(drop=True))
        self.assertEqual(len(feature_matrix(a, "multiscale_ema").columns), len(cols))
        first = a[(a.engine_id == 2) & (a.cycle == 1)].iloc[0]
        self.assertEqual(first["s2_mean_30"], first["s2"])

    def test_training_target_capped_but_evaluation_label_uncapped(self):
        raw = frame_for([(1, range(1, 161))])
        uncapped = add_rul_labels(raw)
        capped_training = uncapped.RUL.clip(upper=125)
        self.assertEqual(int(capped_training.iloc[0]), 125)
        self.assertEqual(int(uncapped.RUL.iloc[0]), 159)

    def test_fold_assignments_are_engine_disjoint_and_cover_all(self):
        folds = engine_kfold_splits(range(1, 101), n_splits=5, random_state=42)
        validations = [int(engine) for _, val in folds for engine in val]
        self.assertEqual(len(validations), 100)
        self.assertEqual(len(set(validations)), 100)
        for train, val in folds:
            self.assertTrue(set(train).isdisjoint(val))

    def test_signed_error_reports_positive_as_overestimation(self):
        metrics = regression_metrics([10, 10, 10], [12, 8, 10])
        self.assertAlmostEqual(metrics["mean_signed_error"], 0.0)
        self.assertEqual(metrics["overestimated_prediction_count"], 1)
        self.assertEqual(metrics["maximum_overestimation"], 2.0)

    def test_live_window_with_only_useful_sensors_is_serving_compatible(self):
        class DummyModel:
            def predict(self, features):
                self.columns = list(features.columns)
                return np.array([37.0])

        bundle = XGBoostInferenceBundle.__new__(XGBoostInferenceBundle)
        bundle.models = [DummyModel()]
        bundle.feature_config = "baseline"
        bundle.config = {"rul_cap": 125}
        rows = []
        for cycle in range(30, 33):
            row = {"engine_id": 9, "cycle": cycle, "setting_1": 0.0, "setting_2": 0.1, "setting_3": 100.0}
            row.update({sensor: float(cycle) for sensor in USEFUL_SENSORS})
            rows.append(row)
        self.assertEqual(bundle.predict_from_dataframe(pd.DataFrame(rows)), 37.0)

    def test_degradation_features_are_causal_and_engine_isolated(self):
        short = frame_for([(1, range(1, 12)), (2, range(1, 12))])
        extended = frame_for([(1, range(1, 16)), (2, range(1, 16))])
        a = make_features(short, "multiscale_ema_degradation")
        b = make_features(extended, "multiscale_ema_degradation")
        cols = FEATURE_CONFIGS["multiscale_ema_degradation"]
        pd.testing.assert_frame_equal(a[cols], b[b.cycle <= 11][cols].reset_index(drop=True))
        first_e2 = a[(a.engine_id == 2) & (a.cycle == 1)].iloc[0]
        self.assertEqual(first_e2["s2_deg_rate_5"], 0.0)
        self.assertEqual(first_e2["s2_rel_hist_mean"], 0.0)

    def test_preprocessor_refuses_unfit_transform_and_avoids_val_leakage(self):
        train_df = frame_for([(1, range(1, 20)), (2, range(1, 20))])
        val_df = frame_for([(3, range(1, 20))])
        val_shifted = val_df.copy()
        val_shifted["s2"] = val_shifted["s2"] + 1000.0

        unfit = XGBoostPreprocessor(mode="regime_ema15")
        with self.assertRaises(RuntimeError):
            unfit.transform(val_df)

        prep = XGBoostPreprocessor(mode="regime_ema15")
        tr_out = prep.fit_transform(train_df)
        va_clean = prep.transform(val_df)
        va_shift = prep.transform(val_shifted)
        self.assertGreater(va_shift["s2"].mean(), va_clean["s2"].mean() + 100.0)
        self.assertLess(abs(tr_out["s2"].mean()), 1.0)

    def test_feature_order_mismatch_is_rejected_and_bundle_roundtrips(self):
        raw = frame_for([(1, range(1, 25)), (2, range(1, 25)), (3, range(1, 25))])
        prep = XGBoostPreprocessor(mode="regime_ema15")
        prepped = prep.fit_transform(raw[raw.engine_id <= 2])
        feat = make_features(prepped, "multiscale_ema_degradation")
        X = feature_matrix(feat, "multiscale_ema_degradation")
        y = add_rul_labels(prepped, cap=130)["RUL"].to_numpy(dtype=np.float32)

        model = build_model(random_state=42, n_estimators=10, early_stopping_rounds=None)
        model.fit(X, y)

        with tempfile.TemporaryDirectory() as tmp:
            import joblib
            bdir = Path(tmp) / "bundle"
            bdir.mkdir()
            save_artifacts(model, bdir / "model.json", FEATURE_CONFIGS["multiscale_ema_degradation"])
            joblib.dump(prep, bdir / "normalizer.joblib")
            joblib.dump(
                {
                    "feature_config": "multiscale_ema_degradation",
                    "feature_columns": list(FEATURE_CONFIGS["multiscale_ema_degradation"]),
                    "preprocessing_mode": "regime_ema15",
                    "rul_cap": 130,
                },
                bdir / "xgboost_metadata.joblib",
            )
            bundle = XGBoostInferenceBundle(bdir)
            val_raw = raw[raw.engine_id == 3]
            stream_pred = bundle.predict_from_dataframe(val_raw)
            batch_pred = float(predict_frame(val_raw, bdir)["predicted_rul"].iloc[0])
            self.assertAlmostEqual(stream_pred, batch_pred, places=4)

            # Corrupt feature order in metadata -> must raise ValueError
            bad_meta = joblib.load(bdir / "xgboost_metadata.joblib")
            bad_meta["feature_columns"] = list(reversed(bad_meta["feature_columns"]))
            joblib.dump(bad_meta, bdir / "xgboost_metadata.joblib")
            with self.assertRaisesRegex(ValueError, "Feature order mismatch"):
                XGBoostInferenceBundle(bdir)


if __name__ == "__main__":
    unittest.main()
