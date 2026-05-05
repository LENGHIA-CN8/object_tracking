from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from src.data.sequence import write_gt


def create_demo_subset(out_root: Path, frames: int = 40) -> Path:
    seq = out_root / "seq001_synthetic"
    frame_dir = seq / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    boxes = []
    for i in range(frames):
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        image[:] = (35, 35, 35)
        x = 30 + i * 3
        y = 70 + int(18 * np.sin(i / 5.0))
        w, h = 54, 42
        cv.rectangle(image, (x, y), (x + w, y + h), (30, 180, 240), -1)
        cv.circle(image, (x + 14, y + 14), 6, (255, 255, 255), -1)
        cv.line(image, (0, 190), (319, 210), (90, 90, 90), 2)
        cv.imwrite(str(frame_dir / f"{i:06d}.jpg"), image)
        boxes.append((float(x), float(y), float(w), float(h)))
    write_gt(seq / "gt.txt", boxes)
    (seq / "meta.json").write_text(
        json.dumps({"source": "synthetic", "class": "rectangle", "frames": frames}, indent=2)
    )
    return seq


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a small synthetic subset for pipeline smoke tests.")
    parser.add_argument("--out", default=Path("data/demo_subset"), type=Path)
    parser.add_argument("--frames", default=40, type=int)
    args = parser.parse_args()
    seq = create_demo_subset(args.out, args.frames)
    print(f"Wrote {seq}")


if __name__ == "__main__":
    main()
