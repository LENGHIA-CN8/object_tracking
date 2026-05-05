from __future__ import annotations

import argparse
from pathlib import Path

from src.data.otb import DEFAULT_SMALL_SEQUENCES, download_otb


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OTB sequences from the Wayback Machine archive.")
    parser.add_argument("--out", default=Path("data/raw/OTB"), type=Path)
    parser.add_argument("--dataset", default="OTB100", choices=["OTB50", "OTB100"])
    parser.add_argument(
        "--small",
        action="store_true",
        help="Download a small default subset useful for P1.3 instead of the full dataset.",
    )
    parser.add_argument("--sequences", nargs="*", default=None, help="Specific sequence names, e.g. Basketball Car1 Dog1.")
    parser.add_argument("--no-unzip", action="store_true")
    parser.add_argument("--delete-zip", action="store_true")
    parser.add_argument("--retries", default=4, type=int)
    parser.add_argument("--sleep", default=8.0, type=float, help="Base sleep seconds between retries.")
    args = parser.parse_args()

    sequences = args.sequences
    if args.small and sequences is None:
        sequences = DEFAULT_SMALL_SEQUENCES

    paths = download_otb(
        args.out,
        dataset=args.dataset,
        sequences=sequences,
        unzip=not args.no_unzip,
        keep_zip=not args.delete_zip,
        retries=args.retries,
        sleep=args.sleep,
    )
    print(f"Downloaded {len(paths)} zip files to {args.out}")


if __name__ == "__main__":
    main()
