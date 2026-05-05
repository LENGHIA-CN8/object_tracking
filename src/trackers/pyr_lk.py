from __future__ import annotations

import cv2 as cv
import numpy as np

from src.trackers.base import BBox, clip_bbox


class PyramidLKTracker:
    name = "pyr_lk"

    def __init__(self, max_corners: int = 120, quality: float = 0.01, min_distance: int = 5):
        self.max_corners = max_corners
        self.quality = quality
        self.min_distance = min_distance
        self.prev_gray: np.ndarray | None = None
        self.points: np.ndarray | None = None
        self.bbox: BBox | None = None

    def init(self, frame: np.ndarray, bbox: BBox) -> None:
        self.prev_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        self.bbox = clip_bbox(bbox, frame.shape[1], frame.shape[0])
        self.points = self._detect_points(self.prev_gray, self.bbox)

    def update(self, frame: np.ndarray) -> BBox:
        if self.prev_gray is None or self.bbox is None:
            raise RuntimeError("Tracker must be initialized before update().")

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        if self.points is None or len(self.points) < 4:
            self.points = self._detect_points(self.prev_gray, self.bbox)
        if self.points is None or len(self.points) == 0:
            self.prev_gray = gray
            return self.bbox

        next_pts, status, _ = cv.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if next_pts is None or status is None:
            self.prev_gray = gray
            return self.bbox

        good_old = self.points[status.reshape(-1) == 1].reshape(-1, 2)
        good_new = next_pts[status.reshape(-1) == 1].reshape(-1, 2)
        if len(good_new) < 4:
            self.prev_gray = gray
            return self.bbox

        motion = good_new - good_old
        median = np.median(motion, axis=0)
        distance = np.linalg.norm(motion - median, axis=1)
        keep = distance < max(2.0, np.median(distance) * 2.5)
        good_old = good_old[keep]
        good_new = good_new[keep]
        if len(good_new) < 4:
            self.prev_gray = gray
            return self.bbox

        dx, dy = np.median(good_new - good_old, axis=0)
        scale = self._estimate_scale(good_old, good_new)
        x, y, w, h = self.bbox
        cx = x + w / 2.0 + float(dx)
        cy = y + h / 2.0 + float(dy)
        w = max(1.0, w * scale)
        h = max(1.0, h * scale)
        self.bbox = clip_bbox((cx - w / 2.0, cy - h / 2.0, w, h), frame.shape[1], frame.shape[0])
        self.prev_gray = gray
        self.points = self._detect_points(gray, self.bbox)
        return self.bbox

    def _detect_points(self, gray: np.ndarray, bbox: BBox) -> np.ndarray | None:
        x, y, w, h = [int(round(v)) for v in bbox]
        mask = np.zeros_like(gray)
        mask[y : y + h, x : x + w] = 255
        points = cv.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=7,
        )
        return points

    @staticmethod
    def _estimate_scale(old: np.ndarray, new: np.ndarray) -> float:
        if len(old) < 6:
            return 1.0
        old_center = np.median(old, axis=0)
        new_center = np.median(new, axis=0)
        old_dist = np.linalg.norm(old - old_center, axis=1)
        new_dist = np.linalg.norm(new - new_center, axis=1)
        valid = old_dist > 1.0
        if valid.sum() < 4:
            return 1.0
        ratios = new_dist[valid] / old_dist[valid]
        return float(np.clip(np.median(ratios), 0.85, 1.15))
