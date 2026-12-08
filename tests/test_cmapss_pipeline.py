"""Standard-library unit checks for FD001 data and XGBoost features."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.cmapss import RAW_COLUMNS, add_rul_labels, validate_cmapss
from ml.common.splitting import split_engine_ids
from ml.xgboost.features import SENSORS, make_features


def make_frame(engine_cycles):
    rows = []
    for engine_id, cycles in engine_cycles:
        for cycle in cycles:
            row = [engine_id, cycle, 0.1, 0.2, 0.3]
            row += [float(engine_id * 100 + cycle + sensor) for sensor in range(1, 22)]
            rows.append(row)
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


class CMapssPipelineTests(unittest.TestCase):
    def test_validation_sorts_cycles_and_engines(self):
        frame = make_frame([(2, [1, 2, 3]), (1, [1, 2])]).sample(frac=1, random_state=5)
        result = validate_cmapss(frame)
        self.assertEqual(list(zip(result.engine_id, result.cycle)),
                         [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3)])

    def test_duplicate_cycle_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_cmapss(make_frame([(1, [1, 2, 2])]))

    def test_missing_cycle_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing/non-contiguous"):
            validate_cmapss(make_frame([(1, [1, 3])]))

    def test_schema_and_non_finite_values_are_rejected(self):
        frame = make_frame([(1, [1, 2])])
        with self.assertRaisesRegex(ValueError, "Expected columns"):
            validate_cmapss(frame.rename(columns={"s1": "sensor1"}))
        frame.loc[0, "s2"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_cmapss(frame)

    def test_rolling_features_are_isolated_by_engine(self):
        result = make_features(make_frame([(1, [1, 2]), (2, [1, 2])]))
        row_1 = result.query("engine_id == 1 and cycle == 1").iloc[0]
        row_2 = result.query("engine_id == 2 and cycle == 1").iloc[0]
        for sensor in SENSORS:
            self.assertEqual(row_1[f"{sensor}_mean_5"], row_1[sensor])
            self.assertEqual(row_2[f"{sensor}_mean_5"], row_2[sensor])

    def test_rolling_features_do_not_depend_on_future_cycles(self):
        short = make_features(make_frame([(1, [1, 2, 3])])).set_index("cycle")
        extended = make_features(make_frame([(1, [1, 2, 3, 4])])).set_index("cycle")
        columns = [f"{sensor}_{stat}_{window}" for sensor in SENSORS
                   for stat, window in (("mean", 5), ("std", 5), ("mean", 15))]
        pd.testing.assert_frame_equal(short.loc[[1, 2, 3], columns],
                                      extended.loc[[1, 2, 3], columns])

    def test_rul_boundaries_and_optional_cap(self):
        frame = make_frame([(1, [1, 2, 3, 4]), (2, [1, 2, 3])])
        uncapped, capped = add_rul_labels(frame), add_rul_labels(frame, cap=2)
        self.assertEqual(uncapped.query("engine_id == 1").RUL.tolist(), [3, 2, 1, 0])
        self.assertEqual(uncapped.query("engine_id == 2").RUL.tolist(), [2, 1, 0])
        self.assertEqual(capped.query("engine_id == 1").RUL.tolist(), [2, 2, 1, 0])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            add_rul_labels(frame, cap=0)

    def test_split_is_disjoint_reproducible_and_persisted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "split.json"
            train, validation = split_engine_ids(range(1, 101), split_path=path)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(set(train).isdisjoint(validation))
            self.assertEqual(set(train) | set(validation), set(range(1, 101)))
            self.assertEqual(saved["train_engine_ids"], train)
            self.assertEqual(saved["validation_engine_ids"], validation)
            self.assertEqual(split_engine_ids(range(1, 101), random_state=7, split_path=path),
                             (train, validation))
            with self.assertRaisesRegex(ValueError, "does not match"):
                split_engine_ids(range(1, 99), split_path=path)


if __name__ == "__main__":
    unittest.main()
