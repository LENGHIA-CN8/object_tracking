from __future__ import annotations

import cv2 as cv
import numpy as np

from src.trackers.base import BBox, clip_bbox


class OpenCVTracker:
    def __init__(self, kind: str):
        self.kind = kind.lower()
        self.name = self.kind
        self.tracker = self._create_tracker(self.kind)
        self.bbox: BBox | None = None

    def init(self, frame: np.ndarray, bbox: BBox) -> None:
        self.bbox = clip_bbox(bbox, frame.shape[1], frame.shape[0])
        init_box = tuple(int(round(v)) for v in self.bbox)
        ok = self.tracker.init(frame, init_box)
        if ok is False:
            raise RuntimeError(f"OpenCV tracker {self.kind} failed to initialize.")

    def update(self, frame: np.ndarray) -> BBox:
        ok, bbox = self.tracker.update(frame)
        if ok:
            self.bbox = clip_bbox(bbox, frame.shape[1], frame.shape[0])
        if self.bbox is None:
            raise RuntimeError("Tracker returned no bbox before initialization.")
        return self.bbox

    @staticmethod
    def _create_tracker(kind: str):
        constructors = [
            f"Tracker{kind.upper()}_create",
        ]
        namespaces = [cv]
        if hasattr(cv, "legacy"):
            namespaces.append(cv.legacy)
        for namespace in namespaces:
            for ctor in constructors:
                if hasattr(namespace, ctor):
                    return getattr(namespace, ctor)()
        available = ", ".join(sorted(name for name in dir(cv) if name.startswith("Tracker")))
        raise RuntimeError(
            f"OpenCV tracker '{kind}' is not available. Install opencv-contrib-python. Available: {available}"
        )
