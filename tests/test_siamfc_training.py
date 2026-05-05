import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from src.data.sequence import write_gt
from src.data.siamfc_pairs import SiamFCPairDataset
from src.models.siamfc import SiamFCNet, make_response_label


class SiamFCTrainingTest(unittest.TestCase):
    def test_model_forward_shape(self):
        model = SiamFCNet(out_channels=8)
        exemplar = torch.randn(2, 3, 127, 127)
        search = torch.randn(2, 3, 255, 255)
        response = model(exemplar, search)
        self.assertEqual(tuple(response.shape), (2, 1, 17, 17))

    def test_label_shape(self):
        label = make_response_label(size=17, radius=2)
        self.assertEqual(tuple(label.shape), (1, 17, 17))
        self.assertEqual(float(label[0, 8, 8]), 1.0)

    def test_pair_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "subset"
            seq = root / "Seq"
            frames = seq / "frames"
            frames.mkdir(parents=True)
            boxes = []
            for i in range(3):
                image = np.zeros((160, 180, 3), dtype=np.uint8)
                x = 30 + i * 3
                y = 40
                cv.rectangle(image, (x, y), (x + 40, y + 30), (255, 255, 255), -1)
                cv.imwrite(str(frames / f"{i:06d}.jpg"), image)
                boxes.append((x, y, 40, 30))
            write_gt(seq / "gt.txt", boxes)

            dataset = SiamFCPairDataset(root, pairs_per_epoch=2)
            exemplar, search = dataset[0]
            self.assertEqual(tuple(exemplar.shape), (3, 127, 127))
            self.assertEqual(tuple(search.shape), (3, 255, 255))


if __name__ == "__main__":
    unittest.main()
