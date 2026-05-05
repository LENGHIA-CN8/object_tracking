import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipIf(importlib.util.find_spec("cv2") is None, "opencv-python is not installed")
class SmokePipelineTest(unittest.TestCase):
    def test_synthetic_pipeline_with_pyramid_lk(self):
        from src.create_demo_subset import create_demo_subset
        from src.run_tracker import run_tracker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "subset"
            seq = create_demo_subset(root, frames=8)
            result = run_tracker("pyr_lk", seq)
            self.assertEqual(len(result["boxes"]), 8)
            self.assertIn("mean_iou", result["metrics"])


if __name__ == "__main__":
    unittest.main()
