"""Drift monitor data gating tests that do not need a live Evidently service."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ml.common.labels import USEFUL_SENSORS
from monitoring.drift_detection import check_drift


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


if __name__ == "__main__":
    unittest.main()
