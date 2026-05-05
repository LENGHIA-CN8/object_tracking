from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

BBox = Sequence[float]


def bbox_iou(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = [float(v) for v in a]
    bx, by, bw, bh = [float(v) for v in b]
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_w = max(0.0, min(ax2, bx2) - max(ax, bx))
    inter_h = max(0.0, min(ay2, by2) - max(ay, by))
    inter = inter_w * inter_h
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
    return 0.0 if union <= 0 else inter / union


def center_error(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = [float(v) for v in a]
    bx, by, bw, bh = [float(v) for v in b]
    ac = np.array([ax + aw / 2.0, ay + ah / 2.0], dtype=np.float32)
    bc = np.array([bx + bw / 2.0, by + bh / 2.0], dtype=np.float32)
    return float(np.linalg.norm(ac - bc))


def success_auc(ious: Iterable[float]) -> float:
    values = np.asarray(list(ious), dtype=np.float32)
    if values.size == 0:
        return 0.0
    thresholds = np.linspace(0.0, 1.0, 101)
    success = [(values >= t).mean() for t in thresholds]
    integrate = getattr(np, "trapezoid", np.trapz)
    return float(integrate(success, thresholds))


def summarize_metrics(pred_boxes: list[BBox], gt_boxes: list[BBox], fps: float) -> dict[str, float]:
    n = min(len(pred_boxes), len(gt_boxes))
    if n == 0:
        return {
            "frames": 0,
            "mean_iou": 0.0,
            "precision_20": 0.0,
            "success_auc": 0.0,
            "mean_center_error": 0.0,
            "fps": fps,
        }
    ious = [bbox_iou(pred_boxes[i], gt_boxes[i]) for i in range(n)]
    errors = [center_error(pred_boxes[i], gt_boxes[i]) for i in range(n)]
    return {
        "frames": float(n),
        "mean_iou": float(np.mean(ious)),
        "precision_20": float(np.mean(np.asarray(errors) <= 20.0)),
        "success_auc": success_auc(ious),
        "mean_center_error": float(np.mean(errors)),
        "fps": float(fps),
    }
