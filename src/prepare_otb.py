from __future__ import annotations

import argparse
from pathlib import Path

from src.data.otb import prepare_otb_subset


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert extracted OTB sequences to the project tracking format.")
    parser.add_argument("--otb-root", default=Path("data/raw/OTB"), type=Path)
    parser.add_argument("--out", default=Path("data/otb_subset"), type=Path)
    parser.add_argument("--sequences", nargs="*", default=None)
    parser.add_argument("--max-seq", default=None, type=int)
    parser.add_argument("--max-frames", default=None, type=int)
    args = parser.parse_args()

    prepared = prepare_otb_subset(
        args.otb_root,
        args.out,
        sequences=args.sequences,
        max_seq=args.max_seq,
        max_frames=args.max_frames,
    )
    print(f"Prepared {len(prepared)} OTB sequences in {args.out}")
    for path in prepared:
        print(path)


if __name__ == "__main__":
    main()
