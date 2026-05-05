import tempfile
import unittest
from pathlib import Path

from src.data.imagenet_vid import parse_annotation


XML = """<annotation>
  <object>
    <name>car</name>
    <trackid>7</trackid>
    <bndbox>
      <xmin>10</xmin>
      <ymin>20</ymin>
      <xmax>40</xmax>
      <ymax>70</ymax>
    </bndbox>
  </object>
</annotation>
"""


class ImageNetVIDTest(unittest.TestCase):
    def test_parse_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "000000.xml"
            path.write_text(XML)
            bbox, meta = parse_annotation(path)
            self.assertEqual(bbox, (10.0, 20.0, 30.0, 50.0))
            self.assertEqual(meta["class"], "car")
            self.assertEqual(meta["trackid"], "7")


if __name__ == "__main__":
    unittest.main()
