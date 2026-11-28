"""Next-activity evaluation metrics."""

import math
import unittest
import warnings

import torch
from torch.utils.data import DataLoader

from caesg.data import collate_prefix_batch
from caesg.train import _metric_dict, evaluate, macro_gmean
from tests.helpers import setup_data, small_model


class MetricTests(unittest.TestCase):
    def test_nll_independent_of_batch_partition(self):
        _, encoder, ds = setup_data()
        model = small_model(encoder).eval()
        metrics = []
        for batch_size in [1, 3, 4]:
            loader = DataLoader(ds, batch_size=batch_size, collate_fn=collate_prefix_batch)
            loss, report = evaluate(model, loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"), 3)
            metrics.append(report["nll"])
            self.assertEqual(loss, report["nll"])
        self.assertAlmostEqual(metrics[0], metrics[1], places=6)
        self.assertAlmostEqual(metrics[0], metrics[2], places=6)

    def test_macro_gmean_matches_reference_definition(self):
        # Recalls: 1/2, 1/2, 1; specificities: 1, 2/3, 3/4.
        expected = math.sqrt((2.0 / 3.0) * ((1.0 + 2.0 / 3.0 + 3.0 / 4.0) / 3.0))
        self.assertAlmostEqual(macro_gmean([0, 0, 1, 1, 2], [0, 1, 1, 2, 2]), expected)

    def test_macro_metrics_use_observed_and_predicted_classes(self):
        # An absent fourth activity must not add a zero-valued class to the
        # average, even when the caller still passes the global class count.
        report = _metric_dict([0, 0, 1, 1], [0, 0, 1, 1], 0.0, num_classes=4)
        self.assertAlmostEqual(report["precision"], 1.0)
        self.assertAlmostEqual(report["recall"], 1.0)
        self.assertAlmostEqual(report["f1"], 1.0)

    def test_single_label_metrics_do_not_warn(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            report = _metric_dict([1], [1], 0.0, num_classes=4)
            macro_gmean([1], [1], num_classes=4)
        self.assertEqual(report["f1"], 1.0)
        self.assertFalse(any("single label" in str(item.message) for item in caught))


if __name__ == "__main__":
    unittest.main()
