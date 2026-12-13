"""Drift monitor data gating tests that do not need a live Evidently service."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ml.common.labels import USEFUL_SENSORS
from monitoring.drift_detection import check_drift, extract_evidently_decision


class DriftDetectionTests(unittest.TestCase):
    def test_insufficient_live_rows_do_not_trigger_retraining(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.csv"
            live = root / "live.csv"
            pd.DataFrame([{sensor: float(i) for sensor in USEFUL_SENSORS} for i in range(25)]).to_csv(reference, index=False)
            pd.DataFrame([{sensor: float(i) for sensor in USEFUL_SENSORS} for i in range(5)]).to_csv(live, index=False)
            result = check_drift(reference, live, dry_run=False, state_path=root / "state.json")
            self.assertEqual(result["status"], "insufficient_data")
            self.assertFalse(result["retraining_triggered"])

    def test_extract_evidently_decision_uses_snapshot_metrics(self):
        fake_snapshot = {
            "metrics": [
                {
                    "config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
                    "value": {"count": 5.0, "share": 5.0 / 14.0},
                },
                {
                    "config": {"type": "evidently:metric_v2:ValueDrift", "column": "s4", "threshold": 0.05, "method": "K-S p_value"},
                    "value": 1e-10,
                },
                {
                    "config": {"type": "evidently:metric_v2:ValueDrift", "column": "s2", "threshold": 0.05, "method": "K-S p_value"},
                    "value": 0.85,
                },
            ]
        }
        decision = extract_evidently_decision(fake_snapshot, drift_share_threshold=0.3)
        self.assertTrue(decision["dataset_drift"])
        self.assertEqual(decision["n_drifted"], 5)
        self.assertAlmostEqual(decision["drifted_feature_share"], 5.0 / 14.0)
        self.assertIn("s4", decision["drifted_features"])
        self.assertNotIn("s2", decision["drifted_features"])

    def test_extract_evidently_decision_handles_wasserstein_distance(self):
        fake_snapshot = {
            "metrics": [
                {
                    "config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
                    "value": {"count": 5.0, "share": 5.0 / 14.0},
                },
                {
                    "config": {"type": "evidently:metric_v2:ValueDrift", "column": "s4", "threshold": 0.8, "method": "Wasserstein distance (normed)"},
                    "value": 2.45,
                },
                {
                    "config": {"type": "evidently:metric_v2:ValueDrift", "column": "s2", "threshold": 0.8, "method": "Wasserstein distance (normed)"},
                    "value": 0.12,
                },
            ]
        }
        decision = extract_evidently_decision(fake_snapshot, drift_share_threshold=0.3)
        self.assertTrue(decision["dataset_drift"])
        self.assertEqual(decision["n_drifted"], 5)
        self.assertIn("s4", decision["drifted_features"])
        self.assertNotIn("s2", decision["drifted_features"])


if __name__ == "__main__":
    unittest.main()
