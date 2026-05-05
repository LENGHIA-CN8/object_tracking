"""
Utility script to auto-populate the report template with benchmark data.
Reads benchmark CSV and updates the report template with actual results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def load_benchmark_csv(csv_path: Path) -> pd.DataFrame:
    """Load benchmark CSV file."""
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


def generate_results_table(df: pd.DataFrame) -> str:
    """
    Generate markdown table for results section from benchmark DataFrame.
    """
    # Ensure we have the right columns
    required_cols = ['Tracker', 'Mean IoU', 'Precision@20', 'Success AUC', 'FPS']
    
    # Check if all columns exist, use available ones
    available_cols = [col for col in required_cols if col in df.columns]
    
    if 'Tracker' not in available_cols:
        return "Error: 'Tracker' column not found in CSV"
    
    # Create table header
    table = "| " + " | ".join(available_cols) + " |\n"
    table += "| " + " | ".join(["---"] * len(available_cols)) + " |\n"
    
    # Add rows
    for _, row in df.iterrows():
        values = []
        for col in available_cols:
            val = row[col]
            if isinstance(val, float):
                values.append(f"{val:.4f}")
            else:
                values.append(str(val))
        table += "| " + " | ".join(values) + " |\n"
    
    return table


def generate_summary_statistics(df: pd.DataFrame) -> str:
    """
    Generate summary statistics text.
    """
    summary = "\n### 5.4 Summary Statistics\n\n"
    
    for col in df.columns[1:]:  # Skip Tracker column
        best_idx = df[col].idxmax()
        best_tracker = df.loc[best_idx, 'Tracker']
        best_value = df.loc[best_idx, col]
        
        mean_val = df[col].mean()
        std_val = df[col].std()
        
        summary += f"**{col}:**\n"
        summary += f"- Best: {best_tracker} ({best_value:.4f})\n"
        summary += f"- Mean: {mean_val:.4f} ± {std_val:.4f}\n\n"
    
    return summary


def update_report_with_results(
    report_path: Path,
    benchmark_csv: Path,
    output_path: Path | None = None
) -> None:
    """
    Update report template with benchmark results.
    
    Args:
        report_path: Path to the report template
        benchmark_csv: Path to benchmark CSV file
        output_path: Path to save updated report (if None, updates in-place)
    """
    # Read report
    with open(report_path, 'r', encoding='utf-8') as f:
        report_content = f.read()
    
    # Load benchmark data
    df = load_benchmark_csv(benchmark_csv)
    
    # Generate results table
    results_table = generate_results_table(df)
    
    # Find and replace the results table placeholder
    if "| Tracker | Mean IoU | Precision@20 | Success AUC |" in report_content:
        # Replace old table format
        old_table_marker = "| Tracker | Mean IoU | Precision@20 | Success AUC | FPS |"
        if old_table_marker in report_content:
            # Find the end of old table
            start_idx = report_content.find(old_table_marker)
            # Find next section
            end_idx = report_content.find("\n## ", start_idx + 1)
            
            if end_idx == -1:
                end_idx = report_content.find("\n### ", start_idx + 1)
            
            if end_idx > 0:
                # Keep header and separators
                old_table = report_content[start_idx:end_idx]
                # Find where actual data rows start (after header and separator)
                data_start = old_table.find("|\n| ---") + 1
                data_start = old_table.find("\n", data_start) + 1
                
                # Extract header (keep the first 3 lines - header, separator, maybe one empty row)
                lines = old_table.split('\n')
                header_lines = lines[:3]
                
                # Rebuild with new data
                new_table = '\n'.join(header_lines) + '\n'
                
                # Add actual data from CSV
                for _, row in df.iterrows():
                    new_table += f"| {row['Tracker']} | {row.get('Mean IoU', ''):.4f} | {row.get('Precision@20', ''):.4f} | {row.get('Success AUC', ''):.4f} | {row.get('FPS', ''):.2f} |\n"
                
                report_content = report_content[:start_idx] + new_table + report_content[end_idx:]
    
    # Add summary statistics before section 6
    stats_text = generate_summary_statistics(df)
    if "\n## 6. " in report_content:
        insert_idx = report_content.find("\n## 6. ")
        report_content = report_content[:insert_idx] + "\n" + stats_text + report_content[insert_idx:]
    
    # Save updated report
    if output_path is None:
        output_path = report_path
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"Updated report saved to {output_path}")


def create_summary_report(benchmark_csv: Path, output_path: Path) -> None:
    """
    Create a quick summary report from benchmark CSV.
    """
    df = load_benchmark_csv(benchmark_csv)
    
    summary = "# Tracking Benchmark Summary Report\n\n"
    summary += "## Results Overview\n\n"
    summary += generate_results_table(df)
    summary += "\n"
    summary += generate_summary_statistics(df)
    
    # Add rankings
    summary += "\n### Rankings\n\n"
    
    for col in df.columns[1:]:  # Skip Tracker column
        summary += f"#### {col}\n\n"
        df_sorted = df.sort_values(col, ascending=False)
        for i, (_, row) in enumerate(df_sorted.iterrows(), 1):
            summary += f"{i}. {row['Tracker']}: {row[col]:.4f}\n"
        summary += "\n"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print(f"Summary report saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Update report with benchmark results")
    parser.add_argument("--benchmark", type=Path, default=Path("runs/benchmark.csv"),
                       help="Path to benchmark CSV")
    parser.add_argument("--report", type=Path, default=Path("docs/report_template.md"),
                       help="Path to report template")
    parser.add_argument("--output", type=Path,
                       help="Output path for updated report (default: overwrite input)")
    parser.add_argument("--summary", action='store_true',
                       help="Create a separate summary report")
    parser.add_argument("--summary-output", type=Path, default=Path("outputs/benchmark_summary.md"),
                       help="Path for summary report")
    
    args = parser.parse_args()
    
    if not args.benchmark.exists():
        print(f"Error: Benchmark CSV not found at {args.benchmark}")
        return
    
    if not args.report.exists():
        print(f"Error: Report template not found at {args.report}")
        return
    
    # Update main report
    print(f"Updating report with data from {args.benchmark}")
    update_report_with_results(args.report, args.benchmark, args.output)
    
    # Create summary if requested
    if args.summary:
        print(f"Creating summary report...")
        create_summary_report(args.benchmark, args.summary_output)
    
    print("Done!")


if __name__ == "__main__":
    main()
