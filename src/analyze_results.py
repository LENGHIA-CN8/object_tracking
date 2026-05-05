"""
Script for generating analysis reports and batch video visualization for tracking results.
Includes sequence-level statistics, per-frame metrics, and multi-tracker video comparisons.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import defaultdict

import cv2 as cv
import numpy as np
import pandas as pd

from src.metrics import bbox_iou, center_error, success_auc, summarize_metrics


def load_result_json(json_path: Path) -> dict:
    """Load tracking result JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def extract_sequence_name(json_filename: str) -> str:
    """
    Extract sequence name from JSON filename.
    Expected format: {tracker}_{sequence}.json
    """
    parts = json_filename.rsplit('_', 1)
    if len(parts) == 2:
        return parts[1].replace('.json', '')
    return json_filename.replace('.json', '')


def analyze_per_sequence(results_dir: Path) -> dict[str, dict]:
    """
    Analyze results per sequence and per tracker.
    Returns: {sequence_name: {tracker_name: metrics}}
    """
    sequence_data = defaultdict(dict)
    
    json_files = list(results_dir.glob('*.json'))
    print(f"Found {len(json_files)} result files")
    
    for json_file in json_files:
        try:
            result = load_result_json(json_file)
            tracker_name = result.get('tracker', 'unknown')
            
            # Extract sequence name from filename (fallback method)
            filename_parts = json_file.stem.split('_')
            if len(filename_parts) >= 2:
                sequence_name = '_'.join(filename_parts[1:])
            else:
                continue
            
            # Calculate metrics
            pred_boxes = result.get('boxes', [])
            gt_boxes = result.get('gt', [])
            
            metrics = summarize_metrics(pred_boxes, gt_boxes, fps=0)  # FPS calculated later
            
            # Store per-frame metrics
            ious = [bbox_iou(pred, gt) for pred, gt in zip(pred_boxes, gt_boxes)]
            center_errors = [center_error(pred, gt) for pred, gt in zip(pred_boxes, gt_boxes)]
            
            sequence_data[sequence_name][tracker_name] = {
                'metrics': metrics,
                'ious': ious,
                'center_errors': center_errors,
                'num_frames': len(pred_boxes),
                'frames_path': result.get('frames', []),
                'pred_boxes': pred_boxes,
                'gt_boxes': gt_boxes,
            }
            
        except Exception as e:
            print(f"Error processing {json_file}: {e}")
            continue
    
    return sequence_data


def create_per_sequence_reports(sequence_data: dict[str, dict], output_dir: Path) -> None:
    """
    Create detailed reports for each sequence comparing all trackers.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for sequence_name, trackers_data in sorted(sequence_data.items()):
        print(f"\nAnalyzing sequence: {sequence_name}")
        
        rows = []
        for tracker_name, data in trackers_data.items():
            metrics = data['metrics']
            rows.append({
                'Tracker': tracker_name,
                'Frames': data['num_frames'],
                'Mean IoU': metrics.get('mean_iou', 0.0),
                'Precision@20': metrics.get('precision_20', 0.0),
                'Success AUC': metrics.get('success_auc', 0.0),
                'Mean Center Error': metrics.get('mean_center_error', 0.0),
            })
        
        df = pd.DataFrame(rows)
        
        # Save per-sequence results
        output_file = output_dir / f"sequence_{sequence_name}.csv"
        df.to_csv(output_file, index=False)
        print(f"  Saved to {output_file}")
        
        # Print summary
        print(f"  Sequence: {sequence_name}")
        print(df.to_string(index=False))


def create_side_by_side_video(
    sequence_data: dict[str, dict],
    sequence_name: str,
    trackers: list[str],
    output_path: Path,
    fps: float = 20.0
) -> None:
    """
    Create a side-by-side video comparing multiple trackers for a sequence.
    
    Args:
        sequence_data: Data structure containing all results
        sequence_name: Name of the sequence to visualize
        trackers: List of tracker names to include in comparison
        output_path: Path to save output video
        fps: Frames per second for output video
    """
    if sequence_name not in sequence_data:
        print(f"Sequence {sequence_name} not found in results")
        return
    
    trackers_data = sequence_data[sequence_name]
    
    # Filter to requested trackers
    available_trackers = [t for t in trackers if t in trackers_data]
    if not available_trackers:
        print(f"No trackers found for {sequence_name}")
        return
    
    # Load first frame to get dimensions
    first_tracker = available_trackers[0]
    frames_paths = trackers_data[first_tracker]['frames_path']
    
    if not frames_paths:
        print(f"No frames found for {sequence_name}")
        return
    
    first_frame = cv.imread(str(frames_paths[0]), cv.IMREAD_COLOR)
    if first_frame is None:
        print(f"Could not read first frame: {frames_paths[0]}")
        return
    
    h, w = first_frame.shape[:2]
    
    # Calculate grid layout for side-by-side
    n_trackers = len(available_trackers)
    grid_cols = 2
    grid_rows = (n_trackers + 1) // 2
    
    out_w = w * grid_cols
    out_h = h * grid_rows
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv.VideoWriter(
        str(output_path),
        cv.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, out_h),
    )
    
    # Color map for different trackers
    colors_map = {
        'siamfc': (255, 0, 0),      # Blue in BGR
        'csrt': (0, 255, 0),         # Green
        'kcf': (0, 0, 255),          # Red
        'mosse': (255, 255, 0),      # Cyan
        'pyr_lk': (255, 0, 255),     # Magenta
    }
    
    # Number of frames
    n_frames = len(frames_paths)
    
    for frame_idx in range(n_frames):
        # Create composite image
        composite = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        
        for tracker_idx, tracker_name in enumerate(available_trackers):
            row = tracker_idx // grid_cols
            col = tracker_idx % grid_cols
            y_offset = row * h
            x_offset = col * w
            
            # Load frame
            frame_path = frames_paths[frame_idx]
            frame = cv.imread(str(frame_path), cv.IMREAD_COLOR)
            
            if frame is None:
                # Create blank frame with error message
                frame = np.ones((h, w, 3), dtype=np.uint8) * 50
                cv.putText(frame, "Frame not found", (20, h//2),
                          cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            else:
                # Draw bounding box for this tracker
                data = trackers_data[tracker_name]
                if frame_idx < len(data['pred_boxes']):
                    bbox = data['pred_boxes'][frame_idx]
                    x, y, w_bbox, h_bbox = [int(round(v)) for v in bbox]
                    color = colors_map.get(tracker_name.lower(), (0, 255, 255))
                    cv.rectangle(frame, (x, y), (x + w_bbox, y + h_bbox), color, 2)
                
                # Draw ground truth
                if frame_idx < len(data['gt_boxes']):
                    bbox_gt = data['gt_boxes'][frame_idx]
                    x, y, w_bbox, h_bbox = [int(round(v)) for v in bbox_gt]
                    cv.rectangle(frame, (x, y), (x + w_bbox, y + h_bbox), (0, 200, 0), 2)
            
            # Add tracker label
            cv.putText(frame, f"{tracker_name}", (10, 25),
                      cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv.LINE_AA)
            
            # Place frame in composite
            composite[y_offset:y_offset+h, x_offset:x_offset+w] = frame
        
        writer.write(composite)
        
        if (frame_idx + 1) % 30 == 0:
            print(f"  Processed {frame_idx + 1}/{n_frames} frames")
    
    writer.release()
    print(f"Saved side-by-side video to {output_path}")


def create_batch_videos(
    results_dir: Path,
    output_dir: Path,
    trackers: list[str] | None = None,
    fps: float = 20.0
) -> None:
    """
    Create individual videos for each tracker on each sequence.
    
    Args:
        results_dir: Directory containing JSON result files
        output_dir: Directory to save videos
        trackers: List of specific trackers to visualize (None = all)
        fps: Frames per second
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all result JSON files
    json_files = list(results_dir.glob('*.json'))
    
    for json_file in json_files:
        try:
            result = load_result_json(json_file)
            
            # Skip if tracker filter is specified
            tracker_name = result.get('tracker', 'unknown')
            if trackers and tracker_name not in trackers:
                continue
            
            # Extract sequence name from filename
            filename_parts = json_file.stem.split('_')
            if len(filename_parts) < 2:
                continue
            
            sequence_name = '_'.join(filename_parts[1:])
            
            # Prepare data
            frames = [Path(p) for p in result.get('frames', [])]
            boxes = result.get('boxes', [])
            gt = result.get('gt', [])
            
            if not frames:
                continue
            
            # Read first frame
            first = cv.imread(str(frames[0]), cv.IMREAD_COLOR)
            if first is None:
                continue
            
            # Create video
            output_file = output_dir / f"{tracker_name}_{sequence_name}.mp4"
            writer = cv.VideoWriter(
                str(output_file),
                cv.VideoWriter_fourcc(*"mp4v"),
                fps,
                (first.shape[1], first.shape[0]),
            )
            
            # Write frames
            for i, frame_path in enumerate(frames):
                frame = cv.imread(str(frame_path), cv.IMREAD_COLOR)
                if frame is None:
                    continue
                
                # Draw GT
                if i < len(gt):
                    x, y, w_bbox, h_bbox = [int(round(v)) for v in gt[i]]
                    cv.rectangle(frame, (x, y), (x + w_bbox, y + h_bbox), (0, 200, 0), 2)
                    cv.putText(frame, "GT", (x, max(15, y - 5)),
                              cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2, cv.LINE_AA)
                
                # Draw prediction
                if i < len(boxes):
                    x, y, w_bbox, h_bbox = [int(round(v)) for v in boxes[i]]
                    cv.rectangle(frame, (x, y), (x + w_bbox, y + h_bbox), (0, 0, 255), 2)
                    cv.putText(frame, tracker_name, (x, max(15, y - 5)),
                              cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv.LINE_AA)
                
                writer.write(frame)
            
            writer.release()
            print(f"Created video: {output_file}")
            
        except Exception as e:
            print(f"Error processing {json_file}: {e}")
            continue


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate analysis reports and videos")
    parser.add_argument("--results-dir", type=Path, default=Path("runs"),
                       help="Directory containing JSON result files")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                       help="Directory to save reports and videos")
    parser.add_argument("--mode", choices=['reports', 'videos', 'sidebyside', 'all'], default='all',
                       help="Analysis mode")
    parser.add_argument("--sequences", nargs='+',
                       help="Specific sequences to process (for side-by-side)")
    parser.add_argument("--trackers", nargs='+',
                       help="Specific trackers to visualize")
    parser.add_argument("--fps", type=float, default=20.0,
                       help="Frames per second for videos")
    
    args = parser.parse_args()
    
    print("Loading results...")
    sequence_data = analyze_per_sequence(args.results_dir)
    
    if args.mode in ['reports', 'all']:
        print("\nGenerating per-sequence reports...")
        create_per_sequence_reports(sequence_data, args.output_dir / "sequence_reports")
    
    if args.mode in ['videos', 'all']:
        print("\nGenerating individual tracker videos...")
        create_batch_videos(args.results_dir, args.output_dir / "videos",
                          trackers=args.trackers, fps=args.fps)
    
    if args.mode in ['sidebyside', 'all']:
        print("\nGenerating side-by-side comparison videos...")
        sequences = args.sequences if args.sequences else list(sequence_data.keys())[:3]
        trackers_default = ['siamfc', 'csrt', 'kcf', 'mosse', 'pyr_lk']
        trackers = args.trackers if args.trackers else trackers_default
        
        for seq in sequences:
            if seq in sequence_data:
                output_file = args.output_dir / "sidebyside" / f"{seq}_comparison.mp4"
                create_side_by_side_video(sequence_data, seq, trackers, output_file, args.fps)
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
