from __future__ import annotations

from pathlib import Path

from src.trackers.opencv_trackers import OpenCVTracker
from src.trackers.pyr_lk import PyramidLKTracker
from src.trackers.siamfc import SiamFCTracker


def create_tracker(name: str, weights_dir: Path = Path("weights")):
    key = name.lower()
    if key == "pyr_lk":
        return PyramidLKTracker()
    if key == "siamfc":
        candidates = [
            weights_dir / "siamfc.torchscript.pt",
            weights_dir / "siamfc_best.pth",
            weights_dir / "siamfc_last.pth",
        ]
        weight = next((path for path in candidates if path.exists()), None)
        return SiamFCTracker(weight)
    if key in {"kcf", "csrt", "mosse"}:
        return OpenCVTracker(key)
    raise ValueError(f"Unknown tracker: {name}")
