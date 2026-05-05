from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

BBox = tuple[float, float, float, float]


@dataclass
class TrackingResult:
    tracker: str
    sequence: str
    boxes: list[BBox]
    times: list[float]


class Tracker(Protocol):
    name: str

    def init(self, frame: np.ndarray, bbox: BBox) -> None:
        """Initialize tracker with first frame and bbox in x,y,w,h format."""

    def update(self, frame: np.ndarray) -> BBox:
        """Track object on the next frame and return bbox in x,y,w,h format."""


def clip_bbox(bbox: Sequence[float], width: int, height: int) -> BBox:
    x, y, w, h = [float(v) for v in bbox]
    w = max(1.0, w)
    h = max(1.0, h)
    x = min(max(0.0, x), max(0.0, width - 1.0))
    y = min(max(0.0, y), max(0.0, height - 1.0))
    w = min(w, max(1.0, width - x))
    h = min(h, max(1.0, height - y))
    return x, y, w, h


def crop_bbox(frame: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
    x, y, w, h = [int(round(v)) for v in bbox]
    height, width = frame.shape[:2]
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    x2 = max(x + 1, min(x + max(1, w), width))
    y2 = max(y + 1, min(y + max(1, h), height))
    return frame[y:y2, x:x2]
