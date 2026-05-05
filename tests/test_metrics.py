import unittest

from src.metrics import bbox_iou, center_error, summarize_metrics


class MetricsTest(unittest.TestCase):
    def test_iou_identical(self):
        self.assertAlmostEqual(bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_iou_disjoint(self):
        self.assertEqual(bbox_iou((0, 0, 10, 10), (20, 20, 10, 10)), 0.0)

    def test_center_error(self):
        self.assertAlmostEqual(center_error((0, 0, 10, 10), (3, 4, 10, 10)), 5.0)

    def test_summary(self):
        summary = summarize_metrics([(0, 0, 10, 10)], [(0, 0, 10, 10)], fps=12.0)
        self.assertEqual(summary["frames"], 1.0)
        self.assertEqual(summary["mean_iou"], 1.0)
        self.assertEqual(summary["precision_20"], 1.0)
        self.assertEqual(summary["fps"], 12.0)


if __name__ == "__main__":
    unittest.main()
