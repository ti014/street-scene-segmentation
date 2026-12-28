"""Known-answer proofs for dataset-level segmentation metrics."""

import unittest

import torch

from src.evaluation.metrics import SegmentationMetrics


class SegmentationMetricsTest(unittest.TestCase):
    def test_accumulates_unequal_batches_and_ignores_targets(self) -> None:
        metrics = SegmentationMetrics(4)
        metrics.update(torch.tensor([0, 1]), torch.tensor([0, 0]))
        metrics.update(torch.tensor([1, 2, 2, 99]), torch.tensor([1, 1, 2, 255]))
        result = metrics.compute()
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0, 0], [0, 1, 1, 0],
                                                    [0, 0, 1, 0], [0, 0, 0, 0]])
        self.assertEqual(result["iou"], [0.5, 1 / 3, 0.5, None])
        self.assertAlmostEqual(result["miou"], 4 / 9)
        self.assertAlmostEqual(result["pixel_accuracy"], 3 / 5)

    def test_predicted_only_class_counts_as_zero_iou(self) -> None:
        metrics = SegmentationMetrics(3)
        metrics.update(torch.tensor([0, 1]), torch.tensor([0, 0]))
        self.assertEqual(metrics.compute()["iou"], [0.5, 0.0, None])
        self.assertEqual(metrics.compute()["miou"], 0.25)

    def test_all_ignored_pixels_have_no_score(self) -> None:
        metrics = SegmentationMetrics(4)
        metrics.update(torch.tensor([0]), torch.tensor([255]))
        self.assertEqual(metrics.compute()["iou"], [None] * 4)
        self.assertIsNone(metrics.compute()["miou"])
        self.assertIsNone(metrics.compute()["pixel_accuracy"])

    def test_invalid_nonignored_labels_fail(self) -> None:
        metrics = SegmentationMetrics(4)
        with self.assertRaisesRegex(ValueError, "labels must lie"):
            metrics.update(torch.tensor([4]), torch.tensor([0]))


if __name__ == "__main__":
    unittest.main()
