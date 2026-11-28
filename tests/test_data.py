"""Event log preprocessing and prefix indexing."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from caesg.data import FeatureEncoder, PrefixDataset, load_event_log
from tests.helpers import example_frame, sample_config, setup_data


class DataTests(unittest.TestCase):
    def test_timestamps_sort_ties_and_mixed_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = pd.DataFrame({"case": ["01", "01", "01", "02"],
                "activity": ["C", "A", "B", "A"],
                "time": ["2020-01-02T00:00:00Z", "2020-01-01T00:00:00.000Z",
                         "2020-01-01T00:00:00Z", "2020-01-01T00:00:00Z"]})
            frame.to_csv(Path(tmp) / "synthetic.csv", index=False)
            log = load_event_log(sample_config(), Path(tmp))
            self.assertEqual(log["case"].tolist(), ["01", "01", "01", "02"])
            self.assertEqual(log["activity"].tolist(), ["A", "B", "C", "A"])
            self.assertEqual(log["duration"].tolist(), [0., 0., 1., 0.])
            self.assertEqual(log["start_duration"].tolist(), [0., 0., 1., 0.])

    def test_train_only_fitting_unknowns_and_serialization(self):
        frame, encoder, _ = setup_data()
        before = json.dumps(encoder.to_dict(), sort_keys=True)
        unseen = frame.iloc[:3].copy()
        unseen.loc[:, "resource"] = ["new", "[PAD]", None]
        unseen.loc[:, "duration"] = [0., 999., 5000.]
        unseen["amount"] = [float("nan"), 1e12, -1e12]
        trace = encoder.transform_frame(unseen)
        self.assertEqual(trace.attributes["resource"][:2].tolist(), [1, 1])
        self.assertEqual(trace.attributes["amount"][0], 1)
        self.assertEqual(before, json.dumps(encoder.to_dict(), sort_keys=True))
        restored = FeatureEncoder.from_dict(json.loads(before)).transform_frame(unseen)
        np.testing.assert_array_equal(trace.delta, restored.delta)
        np.testing.assert_array_equal(trace.duration_bin, restored.duration_bin)
        self.assertLess(trace.duration_bin.max(), encoder.duration_bin_count)

    def test_prefix_index_and_no_future_features(self):
        frame, encoder, ds = setup_data()
        self.assertEqual(len(ds), 4)
        self.assertEqual([ds[i]["length"] for i in range(len(ds))], [2, 3, 4, 2])
        self.assertEqual(ds[0]["activity"].tolist(), [0, 1])
        self.assertEqual(ds[0]["label"].item(), 2)
        changed = frame.copy()
        changed.loc[2:4, "activity"] = ["A", "C", "B"]
        changed.loc[2:4, "duration"] = [99., 900., 999.]
        future_ds = PrefixDataset(encoder.transform_cases(changed))
        for key in ["activity", "delta", "elapsed_bin", "duration_bin"]:
            torch.testing.assert_close(ds[0][key], future_ds[0][key])
        with self.assertRaises(IndexError):
            _ = ds[len(ds)]

    def test_all_zero_gaps_constant_times(self):
        frame = example_frame()
        frame["duration"] = frame["start_duration"] = 0.0
        encoder = FeatureEncoder(sample_config(), ["A", "B", "C"], 20).fit(frame)
        self.assertEqual(encoder.time_scale, 1.0)
        self.assertEqual(encoder.duration_bin_count, 1)
        self.assertTrue(np.isfinite(encoder.transform_frame(frame.iloc[:5]).delta).all())


if __name__ == "__main__":
    unittest.main()
