from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.data.sequence import iter_sequences
from src.run_tracker import run_tracker


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark trackers on prepared ImageNet VID subset.")
    parser.add_argument("--data", default=Path("data/vid_subset"), type=Path)
    parser.add_argument("--trackers", nargs="+", default=["siamfc", "pyr_lk", "kcf", "csrt"])
    parser.add_argument("--weights-dir", default=Path("weights"), type=Path)
    parser.add_argument("--out", default=Path("runs/benchmark.csv"), type=Path)
    parser.add_argument("--runs-dir", default=Path("runs"), type=Path)
    args = parser.parse_args()

    sequences = iter_sequences(args.data)
    rows = []
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    for seq in tqdm(sequences, desc="Sequences"):
        for tracker in args.trackers:
            try:
                result = run_tracker(tracker, seq.root, args.weights_dir)
            except Exception as exc:
                rows.append({"tracker": tracker, "sequence": seq.name, "error": str(exc)})
                continue
            run_path = args.runs_dir / f"{tracker}_{seq.name}.json"
            run_path.write_text(json.dumps(result, indent=2))
            row = {"tracker": tracker, "sequence": seq.name, "run_path": str(run_path), "error": ""}
            row.update(result["metrics"])
            rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
