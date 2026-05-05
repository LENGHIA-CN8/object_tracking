"""
Visualization script for comparing tracking results across different trackers.
Generates comparison plots, frame-by-frame comparisons, and statistics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rc

# Set font for better display
rc('font', family='DejaVu Sans')


def load_results_from_json(json_path: Path) -> dict:
    """Load tracking results from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def load_benchmark_results(csv_path: Path) -> pd.DataFrame:
    """Load benchmark results from CSV file."""
    df = pd.read_csv(csv_path)
    
    # Handle both formats: detailed (tracker+sequence) or aggregated
    # If both 'tracker' and 'sequence' exist, aggregate by tracker
    if 'tracker' in df.columns and 'sequence' in df.columns:
        # Group by tracker and compute mean of metrics
        metric_cols = ['mean_iou', 'precision_20', 'success_auc', 'mean_center_error', 'fps']
        agg_dict = {col: 'mean' for col in metric_cols if col in df.columns}
        df = df.groupby('tracker', as_index=False).agg(agg_dict)
    
    # Normalize column names to title case with spaces
    df.columns = df.columns.str.replace('_', ' ').str.title()
    df.rename(columns={
        'Tracker': 'Tracker',
        'Mean Iou': 'Mean IoU',
        'Precision 20': 'Precision@20',
        'Success Auc': 'Success AUC',
        'Mean Center Error': 'Mean Center Error',
        'Fps': 'FPS'
    }, inplace=True)
    
    return df


def plot_tracker_comparison_bars(df: pd.DataFrame, metric: str, output_path: Path) -> None:
    """
    Create bar plot comparing trackers on a specific metric.
    
    Args:
        df: DataFrame with columns 'Tracker' and metric
        metric: Metric name to plot (e.g., 'Mean IoU', 'Precision@20', 'Success AUC', 'FPS')
        output_path: Path to save the figure
    """
    plt.figure(figsize=(10, 6))
    
    # Sort by metric value
    df_sorted = df.sort_values(metric, ascending=False)
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    bars = plt.bar(range(len(df_sorted)), df_sorted[metric], color=colors[:len(df_sorted)])
    
    plt.xlabel('Tracker', fontsize=12, fontweight='bold')
    plt.ylabel(metric, fontsize=12, fontweight='bold')
    plt.title(f'Tracker Comparison: {metric}', fontsize=14, fontweight='bold')
    plt.xticks(range(len(df_sorted)), df_sorted['Tracker'], rotation=45, ha='right')
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, df_sorted[metric])):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved comparison plot to {output_path}")
    plt.close()


def plot_all_metrics(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Create comparison plots for all available metrics.
    """
    metrics = df.columns[1:]  # Skip 'Tracker' column
    
    for metric in metrics:
        output_path = output_dir / f'comparison_{metric.lower().replace("@", "").replace(" ", "_")}.png'
        plot_tracker_comparison_bars(df, metric, output_path)


def plot_success_auc_comparison(benchmark_csv: Path, output_path: Path) -> None:
    """
    Create detailed Success AUC comparison plot.
    """
    df = load_benchmark_results(benchmark_csv)
    
    if 'Success AUC' not in df.columns:
        print(f"Warning: 'Success AUC' metric not found in {benchmark_csv}")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot
    df_sorted = df.sort_values('Success AUC', ascending=False)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    bars = ax1.bar(range(len(df_sorted)), df_sorted['Success AUC'], color=colors[:len(df_sorted)])
    ax1.set_xlabel('Tracker', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Success AUC', fontsize=11, fontweight='bold')
    ax1.set_title('Success AUC Comparison', fontsize=12, fontweight='bold')
    ax1.set_xticks(range(len(df_sorted)))
    ax1.set_xticklabels(df_sorted['Tracker'], rotation=45, ha='right')
    
    for bar, value in zip(bars, df_sorted['Success AUC']):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Radar/Line plot
    ax2.plot(df_sorted['Tracker'], df_sorted['Success AUC'], 'o-', linewidth=2, markersize=8, color='#1f77b4')
    ax2.set_xlabel('Tracker', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Success AUC', fontsize=11, fontweight='bold')
    ax2.set_title('Success AUC Trend', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved Success AUC plot to {output_path}")
    plt.close()


def plot_fps_accuracy_tradeoff(df: pd.DataFrame, output_path: Path) -> None:
    """
    Create scatter plot showing accuracy vs speed tradeoff.
    """
    if 'Mean IoU' not in df.columns or 'FPS' not in df.columns:
        print("Warning: 'Mean IoU' or 'FPS' metric not found")
        return
    
    plt.figure(figsize=(10, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, row in df.iterrows():
        color = colors[i % len(colors)]
        plt.scatter(row['FPS'], row['Mean IoU'], s=300, alpha=0.7, color=color)
        plt.annotate(row['Tracker'], (row['FPS'], row['Mean IoU']),
                    xytext=(5, 5), textcoords='offset points', fontsize=10, fontweight='bold')
    
    plt.xlabel('FPS (Speed)', fontsize=12, fontweight='bold')
    plt.ylabel('Mean IoU (Accuracy)', fontsize=12, fontweight='bold')
    plt.title('Accuracy vs Speed Tradeoff', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved accuracy vs speed plot to {output_path}")
    plt.close()


def create_frame_comparison(
    sequences: list[str],
    trackers: list[str],
    results_dir: Path,
    data_dir: Path,
    output_dir: Path,
    frames_per_sequence: int = 3
) -> None:
    """
    Create comparison images showing bounding boxes from different trackers on the same frame.
    
    Args:
        sequences: List of sequence names to compare
        trackers: List of tracker names to compare
        results_dir: Directory containing JSON result files
        data_dir: Directory containing frame images
        output_dir: Directory to save comparison images
        frames_per_sequence: Number of frames to sample from each sequence
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    colors_map = {
        'siamfc': (255, 0, 0),      # Blue in BGR
        'csrt': (0, 255, 0),         # Green
        'kcf': (0, 0, 255),          # Red
        'mosse': (255, 255, 0),      # Cyan
        'pyr_lk': (255, 0, 255),     # Magenta
    }
    
    for sequence in sequences:
        sequence_results = {}
        
        # Load results for all trackers for this sequence
        for tracker in trackers:
            json_file = results_dir / f"{tracker}_{sequence}.json"
            if json_file.exists():
                sequence_results[tracker] = load_results_from_json(json_file)
            else:
                print(f"Warning: {json_file} not found")
                continue
        
        if not sequence_results:
            print(f"No results found for sequence {sequence}")
            continue
        
        # Get frame paths
        first_result = list(sequence_results.values())[0]
        frames = first_result.get('frames', [])
        
        if not frames:
            print(f"No frames found for sequence {sequence}")
            continue
        
        # Sample frames
        frame_indices = np.linspace(0, len(frames) - 1, frames_per_sequence, dtype=int)
        
        for frame_idx in frame_indices:
            frame_path = Path(frames[frame_idx])
            
            if not frame_path.exists():
                print(f"Frame not found: {frame_path}")
                continue
            
            frame = cv.imread(str(frame_path), cv.IMREAD_COLOR)
            if frame is None:
                print(f"Could not read frame: {frame_path}")
                continue
            
            # Draw bounding boxes from all trackers
            for tracker, result in sequence_results.items():
                boxes = result.get('boxes', [])
                if frame_idx < len(boxes):
                    bbox = boxes[frame_idx]
                    x, y, w, h = [int(round(v)) for v in bbox]
                    color = colors_map.get(tracker.lower(), (0, 255, 255))
                    cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv.putText(frame, tracker, (x, max(15, y - 5)),
                              cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv.LINE_AA)
            
            # Draw ground truth if available
            gt = first_result.get('gt', [])
            if frame_idx < len(gt):
                bbox_gt = gt[frame_idx]
                x, y, w, h = [int(round(v)) for v in bbox_gt]
                cv.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
                cv.putText(frame, "GT", (x, max(15, y - 5)),
                          cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2, cv.LINE_AA)
            
            # Save comparison image
            output_file = output_dir / f"{sequence}_frame_{frame_idx:04d}_comparison.png"
            cv.imwrite(str(output_file), frame)
            print(f"Saved comparison image to {output_file}")


def generate_statistics_table(benchmark_csv: Path, output_path: Path) -> None:
    """
    Generate a detailed statistics table and save to file.
    """
    df = load_benchmark_results(benchmark_csv)
    
    # Create summary statistics
    summary = pd.DataFrame({
        'Metric': df.columns[1:],
        'Best Tracker': [df.loc[df[col].idxmax(), 'Tracker'] for col in df.columns[1:]],
        'Best Value': [f"{df[col].max():.4f}" for col in df.columns[1:]],
        'Mean': [f"{df[col].mean():.4f}" for col in df.columns[1:]],
        'Std Dev': [f"{df[col].std():.4f}" for col in df.columns[1:]],
    })
    
    # Save to CSV
    summary.to_csv(output_path, index=False)
    print(f"Saved statistics to {output_path}")
    
    # Also print to console
    print("\n" + "="*80)
    print("STATISTICS SUMMARY")
    print("="*80)
    print(summary.to_string(index=False))
    print("="*80 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize and compare tracking results")
    parser.add_argument("--benchmark", type=Path, default=Path("runs/benchmark.csv"),
                       help="Path to benchmark CSV file")
    parser.add_argument("--results-dir", type=Path, default=Path("runs"),
                       help="Directory containing JSON result files")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                       help="Directory containing frame data")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                       help="Directory to save visualizations")
    parser.add_argument("--sequences", nargs='+', default=['Basketball', 'Jogging', 'Woman'],
                       help="Sequences to create frame comparisons for")
    parser.add_argument("--trackers", nargs='+', default=['siamfc', 'csrt', 'kcf', 'mosse', 'pyr_lk'],
                       help="Trackers to compare")
    parser.add_argument("--frames-per-seq", type=int, default=3,
                       help="Number of frames to sample from each sequence")
    parser.add_argument("--skip-frame-comparison", action='store_true',
                       help="Skip frame-by-frame comparisons")
    parser.add_argument("--skip-plots", action='store_true',
                       help="Skip generating comparison plots")
    
    args = parser.parse_args()
    
    print("Starting comparison visualization...")
    
    # Generate plots if benchmark CSV exists
    if args.benchmark.exists() and not args.skip_plots:
        print(f"\nLoading benchmark results from {args.benchmark}")
        df = load_benchmark_results(args.benchmark)
        
        # Generate individual metric plots
        plot_all_metrics(df, args.output_dir)
        
        # Generate special plots
        plot_success_auc_comparison(args.benchmark, args.output_dir / "comparison_success_auc_detailed.png")
        plot_fps_accuracy_tradeoff(df, args.output_dir / "comparison_accuracy_vs_speed.png")
        
        # Generate statistics
        generate_statistics_table(args.benchmark, args.output_dir / "statistics_summary.csv")
    else:
        print(f"Benchmark CSV not found at {args.benchmark}")
    
    # Create frame comparisons if not skipped
    if not args.skip_frame_comparison:
        print(f"\nCreating frame comparisons for sequences: {args.sequences}")
        create_frame_comparison(
            sequences=args.sequences,
            trackers=args.trackers,
            results_dir=args.results_dir,
            data_dir=args.data_dir,
            output_dir=args.output_dir / "frame_comparisons",
            frames_per_sequence=args.frames_per_seq
        )
    
    print("\nVisualization complete!")


if __name__ == "__main__":
    main()
