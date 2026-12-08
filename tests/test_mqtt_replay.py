"""Local payload tests for the MQTT replay producer."""

import unittest

import pandas as pd

from ml.common.labels import USEFUL_SENSORS
from simulator.replay_mqtt import make_message, make_sensor_offsets, selected_rows


class MqttReplayTests(unittest.TestCase):
    def test_payload_has_consumer_schema_and_all_useful_sensors(self):
        row = {"engine_id": 4, "cycle": 7, "setting1": 0.0, "setting2": 0.1, "setting3": 100.0}
        row.update({sensor: float(i + 1) for i, sensor in enumerate(USEFUL_SENSORS)})
        msg = make_message(row, event_ts=1733600000.0)
        self.assertEqual(msg["engine_id"], 4)
        self.assertEqual(msg["cycle"], 7)
        self.assertEqual(set(msg["sensors"]), set(USEFUL_SENSORS))
        self.assertEqual(msg["event_ts"], 1733600000.0)

    def test_drift_offsets_use_training_standard_deviation(self):
        training = pd.DataFrame({sensor: [0.0, 2.0, 4.0] for sensor in USEFUL_SENSORS})
        offsets = make_sensor_offsets(training, 2.5)
        for sensor in ("s4", "s7", "s11", "s12", "s15"):
            self.assertAlmostEqual(offsets[sensor], 2.5 * training[sensor].std(ddof=0))
        self.assertEqual(len(offsets), 5)

    def test_selected_engine_cycles_remain_sorted(self):
        data = pd.DataFrame({"engine_id": [2, 1, 1], "cycle": [1, 2, 1]})
        rows = list(selected_rows(data, "1"))
        self.assertEqual([row.cycle for row in rows], [1, 2])


if __name__ == "__main__":
    unittest.main()
