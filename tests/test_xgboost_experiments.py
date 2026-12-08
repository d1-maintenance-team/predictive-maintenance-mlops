"""Unit checks for causal features, target protocol, and engine fold boundaries."""

import unittest

import numpy as np
import pandas as pd

from ml.common.cmapss import RAW_COLUMNS, add_rul_labels
from ml.common.labels import USEFUL_SENSORS
from ml.xgboost.features import FEATURE_CONFIGS, feature_matrix, make_features
from ml.xgboost.predict import XGBoostInferenceBundle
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


if __name__ == "__main__":
    unittest.main()
