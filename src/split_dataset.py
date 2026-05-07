from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from src.data.sequence import iter_sequences


def split_sequences(
    source_root: Path,
    train_out: Path,
    test_out: Path,
    train_ratio: float = 0.8,
    seed: int = 13,
    copy_mode: str = "copy",
) -> dict:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("--train-ratio must be in (0, 1)")

    sequences = sorted(iter_sequences(source_root), key=lambda s: s.name.lower())
    if len(sequences) < 2:
        raise ValueError(f"Need at least 2 sequences in {source_root} to split train/test")

    names = [seq.name for seq in sequences]
    rng = random.Random(seed)
    rng.shuffle(names)

    n_train = int(round(len(names) * train_ratio))
    n_train = max(1, min(n_train, len(names) - 1))
    train_names = sorted(names[:n_train])
    test_names = sorted(names[n_train:])

    train_out.mkdir(parents=True, exist_ok=True)
    test_out.mkdir(parents=True, exist_ok=True)

    for seq_name in train_names:
        src = source_root / seq_name
        dst = train_out / seq_name
        if dst.exists():
            shutil.rmtree(dst)
        if copy_mode == "copy":
            shutil.copytree(src, dst)
        else:
            dst.symlink_to(src.resolve(), target_is_directory=True)

    for seq_name in test_names:
        src = source_root / seq_name
        dst = test_out / seq_name
        if dst.exists():
            shutil.rmtree(dst)
        if copy_mode == "copy":
            shutil.copytree(src, dst)
        else:
            dst.symlink_to(src.resolve(), target_is_directory=True)

    return {
        "source_root": str(source_root),
        "train_out": str(train_out),
        "test_out": str(test_out),
        "train_ratio": train_ratio,
        "seed": seed,
        "copy_mode": copy_mode,
        "train_sequences": train_names,
        "test_sequences": test_names,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Split prepared tracking sequences into train/test sets by sequence.")
    parser.add_argument("--source", type=Path, default=Path("data/otb_full"), help="Prepared dataset root")
    parser.add_argument("--train-out", type=Path, default=Path("data/otb_train"), help="Output directory for train split")
    parser.add_argument("--test-out", type=Path, default=Path("data/otb_test"), help="Output directory for test split")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Fraction of sequences used for train split")
    parser.add_argument("--seed", type=int, default=13, help="Random seed used for split")
    parser.add_argument(
        "--copy-mode",
        choices=["copy", "symlink"],
        default="copy",
        help="Split materialization mode. 'copy' duplicates data, 'symlink' creates links.",
    )
    parser.add_argument("--manifest", type=Path, default=Path("data/otb_split_manifest.json"))
    args = parser.parse_args()

    result = split_sequences(
        source_root=args.source,
        train_out=args.train_out,
        test_out=args.test_out,
        train_ratio=args.train_ratio,
        seed=args.seed,
        copy_mode=args.copy_mode,
    )

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Train sequences: {len(result['train_sequences'])}")
    print(f"Test sequences: {len(result['test_sequences'])}")
    print(f"Wrote split manifest: {args.manifest}")


if __name__ == "__main__":
    main()
