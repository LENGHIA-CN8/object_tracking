import tempfile
import unittest
from pathlib import Path

from src.data.otb import find_frame_paths, find_groundtruth_path, prepare_otb_subset, read_otb_groundtruth


class OTBTest(unittest.TestCase):
    def test_read_otb_groundtruth_accepts_commas_and_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groundtruth_rect.txt"
            path.write_text("10,20,30,40\n11 21 31 41\n")
            self.assertEqual(read_otb_groundtruth(path), [(10.0, 20.0, 30.0, 40.0), (11.0, 21.0, 31.0, 41.0)])

    def test_prepare_otb_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            seq = root / "Basketball"
            img = seq / "img"
            img.mkdir(parents=True)
            (img / "0001.jpg").write_bytes(b"fake")
            (img / "0002.jpg").write_bytes(b"fake")
            (seq / "groundtruth_rect.txt").write_text("1,2,30,40\n2,3,30,40\n")

            self.assertEqual(find_groundtruth_path(seq), seq / "groundtruth_rect.txt")
            self.assertEqual(len(find_frame_paths(seq)), 2)

            out = Path(tmp) / "prepared"
            prepared = prepare_otb_subset(root, out)
            self.assertEqual(len(prepared), 1)
            self.assertTrue((out / "Basketball" / "gt.txt").exists())
            self.assertTrue((out / "Basketball" / "frames" / "000000.jpg").exists())


if __name__ == "__main__":
    unittest.main()
