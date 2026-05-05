from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2 as cv


def draw_box(frame, bbox, color, label: str) -> None:
    x, y, w, h = [int(round(v)) for v in bbox]
    cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv.putText(frame, label, (x, max(15, y - 5)), cv.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv.LINE_AA)


def visualize(run_path: Path, out_path: Path, fps: float = 20.0) -> None:
    result = json.loads(run_path.read_text())
    frames = [Path(p) for p in result["frames"]]
    boxes = result["boxes"]
    gt = result.get("gt", [])
    if not frames:
        raise ValueError(f"No frames in {run_path}")
    first = cv.imread(str(frames[0]), cv.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"Could not read {frames[0]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv.VideoWriter(
        str(out_path),
        cv.VideoWriter_fourcc(*"mp4v"),
        fps,
        (first.shape[1], first.shape[0]),
    )
    for i, frame_path in enumerate(frames):
        frame = cv.imread(str(frame_path), cv.IMREAD_COLOR)
        if frame is None:
            continue
        if i < len(gt):
            draw_box(frame, gt[i], (0, 200, 0), "gt")
        if i < len(boxes):
            draw_box(frame, boxes[i], (0, 0, 255), result["tracker"])
        writer.write(frame)
    writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render tracking result JSON to an MP4 video.")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fps", default=20.0, type=float)
    args = parser.parse_args()
    visualize(args.run, args.out, args.fps)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
