"""
Helper script for training with full OTB dataset.
Automates: download → prepare → train → benchmark workflow.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Optional


def run_command(cmd: list[str], description: str, check: bool = True) -> int:
    """Run a shell command and print status."""
    print(f"\n{'='*80}")
    print(f"📌 {description}")
    print(f"{'='*80}")
    print(f"Command: {' '.join(cmd)}")
    print()
    
    result = subprocess.run(cmd, check=False)
    
    if result.returncode != 0 and check:
        print(f"\n❌ Error: {description} failed!")
        sys.exit(1)
    elif result.returncode == 0:
        print(f"\n✅ {description} completed!")
    
    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SiamFC with full OTB dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:

  # Full OTB100 workflow
  python -m src.train_full_otb --dataset OTB100 --all

  # Only download and prepare
  python -m src.train_full_otb --dataset OTB100 --download --prepare

  # Only train
  python -m src.train_full_otb --train --epochs 100

  # Download specific sequences
  python -m src.train_full_otb --sequences Basketball Car1 Dog1 --all

  # Benchmark only
  python -m src.train_full_otb --benchmark
        """
    )
    
    parser.add_argument(
        "--dataset",
        choices=["OTB100", "OTB50", "small"],
        default="OTB100",
        help="OTB dataset variant to download"
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        help="Specific sequences to download (overrides --dataset)"
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download OTB dataset"
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Prepare OTB dataset"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train SiamFC"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark on trained model"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate visualizations and reports"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all steps: download → prepare → train → benchmark → visualize"
    )
    
    # Training parameters
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pairs-per-epoch", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--max-frame-gap", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    
    # Paths
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/OTB"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/otb_full"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/full_otb"))
    
    # Other options
    parser.add_argument("--trackers", nargs="+", default=["siamfc", "pyr_lk", "kcf", "csrt", "mosse"])
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--skip-errors", action="store_true")
    
    args = parser.parse_args()
    
    # If no specific action, default to --all
    if not any([args.download, args.prepare, args.train, args.benchmark, args.visualize, args.all]):
        args.all = True
    
    # Expand --all to all steps
    if args.all:
        args.download = args.prepare = args.train = args.benchmark = args.visualize = True
    
    # Step 1: Download
    if args.download:
        if args.sequences:
            cmd = ["python", "-m", "src.download_otb", "--out", str(args.raw_dir)]
            cmd.extend(["--sequences"] + args.sequences)
        else:
            cmd = ["python", "-m", "src.download_otb", "--dataset", args.dataset, "--out", str(args.raw_dir)]
        
        run_command(cmd, f"Downloading {args.dataset if not args.sequences else f'{len(args.sequences)} sequences'}")
    
    # Step 2: Prepare
    if args.prepare:
        cmd = [
            "python", "-m", "src.prepare_otb",
            "--otb-root", str(args.raw_dir),
            "--out", str(args.data_dir)
        ]
        run_command(cmd, "Preparing OTB dataset")
    
    # Step 3: Train
    if args.train:
        cmd = [
            "python", "-m", "src.train_siamfc",
            "--data", str(args.data_dir),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--pairs-per-epoch", str(args.pairs_per_epoch),
            "--lr", str(args.lr),
            "--weight-decay", str(args.weight_decay),
            "--max-frame-gap", str(args.max_frame_gap),
            "--device", args.device,
            "--workers", str(args.workers),
        ]
        run_command(cmd, f"Training SiamFC ({args.epochs} epochs)")
    
    # Step 4: Benchmark
    if args.benchmark:
        cmd = [
            "python", "-m", "src.benchmark",
            "--data", str(args.data_dir),
            "--trackers"] + args.trackers + [
            "--weights-dir", str(args.weights_dir),
            "--out", str(args.runs_dir / "benchmark_full_otb.csv"),
            "--runs-dir", str(args.runs_dir)
        ]
        run_command(cmd, "Running benchmark", check=not args.skip_errors)
    
    # Step 5: Visualize
    if args.visualize:
        benchmark_csv = args.runs_dir / "benchmark_full_otb.csv"
        
        if benchmark_csv.exists():
            # Visualizations
            cmd = [
                "python", "-m", "src.visualize_comparison",
                "--benchmark", str(benchmark_csv),
                "--results-dir", str(args.runs_dir),
                "--output-dir", str(args.output_dir)
            ]
            run_command(cmd, "Generating comparison plots")
            
            # Analysis & Videos
            cmd = [
                "python", "-m", "src.analyze_results",
                "--results-dir", str(args.runs_dir),
                "--output-dir", str(args.output_dir),
                "--mode", "all",
                "--fps", str(args.fps)
            ]
            run_command(cmd, "Generating analysis videos", check=not args.skip_errors)
            
            # Report
            cmd = [
                "python", "-m", "src.update_report",
                "--benchmark", str(benchmark_csv),
                "--report", "docs/report_template.md",
                "--output", "docs/report_full_otb.md",
                "--summary",
                "--summary-output", str(args.output_dir / "benchmark_summary.md")
            ]
            run_command(cmd, "Generating report")
        else:
            print(f"⚠️  Benchmark CSV not found at {benchmark_csv}")
    
    print(f"\n{'='*80}")
    print("✅ All steps completed!")
    print(f"{'='*80}")
    print(f"\nResults saved to:")
    print(f"  - Weights: {args.weights_dir}")
    print(f"  - Benchmark: {args.runs_dir / 'benchmark_full_otb.csv'}")
    print(f"  - Visualizations: {args.output_dir}")
    print(f"  - Report: docs/report_full_otb.md")


if __name__ == "__main__":
    main()
