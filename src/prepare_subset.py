from __future__ import annotations

import argparse
from pathlib import Path

from src.data.imagenet_vid import prepare_subset


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a small ImageNet VID subset for P1.3 tracking.")
    parser.add_argument("--imagenet-root", required=True, type=Path, help="Root containing Data/VID and Annotations/VID.")
    parser.add_argument("--out", default=Path("data/vid_subset"), type=Path)
    parser.add_argument("--max-seq", default=10, type=int)
    parser.add_argument("--max-frames", default=120, type=int)
    parser.add_argument("--classes", nargs="*", default=None, help="Optional ImageNet VID class names to keep.")
    args = parser.parse_args()

    prepared = prepare_subset(
        args.imagenet_root,
        args.out,
        max_seq=args.max_seq,
        max_frames=args.max_frames,
        classes=set(args.classes) if args.classes else None,
    )
    print(f"Prepared {len(prepared)} sequences in {args.out}")
    for path in prepared:
        print(path)


if __name__ == "__main__":
    main()
