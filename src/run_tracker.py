from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.data.sequence import load_sequence, read_frame
from src.metrics import summarize_metrics
from src.tracker_factory import create_tracker


def run_tracker(tracker_name: str, sequence_path: Path, weights_dir: Path = Path("weights")) -> dict:
    seq = load_sequence(sequence_path)
    tracker = create_tracker(tracker_name, weights_dir)
    first = read_frame(seq.frames[0])
    tracker.init(first, seq.gt[0])
    boxes = [tuple(float(v) for v in seq.gt[0])]
    times = [0.0]

    for frame_path in seq.frames[1:]:
        frame = read_frame(frame_path)
        start = time.perf_counter()
        box = tracker.update(frame)
        times.append(time.perf_counter() - start)
        boxes.append(tuple(float(v) for v in box))

    total = sum(times)
    fps = 0.0 if total <= 0 else max(0, len(seq.frames) - 1) / total
    metrics = summarize_metrics(boxes, seq.gt, fps)
    return {
        "tracker": tracker_name,
        "sequence": seq.name,
        "sequence_path": str(sequence_path),
        "frames": [str(p) for p in seq.frames],
        "boxes": boxes,
        "gt": seq.gt,
        "times": times,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one tracker on one prepared sequence.")
    parser.add_argument("--tracker", required=True, choices=["siamfc", "pyr_lk", "kcf", "csrt", "mosse"])
    parser.add_argument("--sequence", required=True, type=Path)
    parser.add_argument("--weights-dir", default=Path("weights"), type=Path)
    parser.add_argument("--out", default=None, type=Path)
    args = parser.parse_args()

    result = run_tracker(args.tracker, args.sequence, args.weights_dir)
    out = args.out or Path("runs") / f"{args.tracker}_{result['sequence']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"Wrote {out}")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
