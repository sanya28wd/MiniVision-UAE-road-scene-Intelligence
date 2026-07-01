#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare safety training reports and rank by macro-F1.")
    parser.add_argument(
        "--reports-dir",
        type=str,
        default="evaluation",
        help="Directory containing safety report JSON files.",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="safety*_report.json",
        help="Glob pattern for report files.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="evaluation/safety_report_comparison.json",
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="evaluation/safety_report_comparison.csv",
        help="Output CSV summary path.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="How many top runs to print.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_metric(report: dict[str, Any], key_path: list[str]) -> float | None:
    current: Any = report
    for key in key_path:
        if not isinstance(current, dict):
            return None
        if key not in current:
            return None
        current = current[key]
    if isinstance(current, (int, float)):
        return float(current)
    return None


def infer_task(report: dict[str, Any]) -> str:
    task = str(report.get("task", "")).strip()
    if task:
        return task
    classes = report.get("classes")
    if isinstance(classes, list) and len(classes) == 2:
        return "Binary Accident Risk Classification"
    if isinstance(classes, list) and len(classes) == 4:
        return "Accident Risk Classification (4-class)"
    return "Unknown"


def build_row(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    test_macro_f1 = extract_metric(report, ["test_metrics", "macro_f1"])
    test_acc = extract_metric(report, ["test_metrics", "accuracy"])
    val_macro_f1 = extract_metric(report, ["best_val_macro_f1"])
    val_acc = extract_metric(report, ["best_val_metrics", "accuracy"])

    # Backward compatibility with older report formats.
    if test_acc is None:
        test_acc = extract_metric(report, ["test_accuracy"])
    if val_acc is None:
        val_acc = extract_metric(report, ["best_val_accuracy"])
    if val_macro_f1 is None:
        val_macro_f1 = extract_metric(report, ["best_val_metrics", "macro_f1"])

    return {
        "file": str(path),
        "task": infer_task(report),
        "epochs": report.get("epochs", report.get("config", {}).get("epochs")),
        "batch_size": report.get("batch_size", report.get("config", {}).get("batch_size")),
        "learning_rate": report.get("learning_rate", report.get("config", {}).get("learning_rate")),
        "test_macro_f1": test_macro_f1,
        "test_accuracy": test_acc,
        "best_val_macro_f1": val_macro_f1,
        "best_val_accuracy": val_acc,
        "checkpoint": report.get("checkpoint", ""),
    }


def sort_key(row: dict[str, Any]) -> tuple[float, float]:
    macro = float(row["test_macro_f1"]) if isinstance(row["test_macro_f1"], (int, float)) else -1.0
    acc = float(row["test_accuracy"]) if isinstance(row["test_accuracy"], (int, float)) else -1.0
    return macro, acc


def main() -> None:
    args = parse_args()
    reports_dir = Path(args.reports_dir).resolve()
    output_json = Path(args.output_json).resolve()
    output_csv = Path(args.output_csv).resolve()

    if not reports_dir.exists():
        raise FileNotFoundError(f"Reports directory not found: {reports_dir}")

    paths = sorted(reports_dir.glob(args.glob))
    if not paths:
        raise RuntimeError(f"No report files found with glob '{args.glob}' in {reports_dir}")

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for path in paths:
        try:
            report = read_json(path)
            rows.append(build_row(path, report))
        except Exception as exc:
            skipped.append({"file": str(path), "error": str(exc)})

    rows.sort(key=sort_key, reverse=True)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "reports_dir": str(reports_dir),
        "pattern": args.glob,
        "runs_found": len(paths),
        "runs_parsed": len(rows),
        "runs_skipped": skipped,
        "best_run": rows[0] if rows else None,
        "runs": rows,
    }
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    headers = [
        "rank",
        "file",
        "task",
        "epochs",
        "batch_size",
        "learning_rate",
        "test_macro_f1",
        "test_accuracy",
        "best_val_macro_f1",
        "best_val_accuracy",
        "checkpoint",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for idx, row in enumerate(rows, start=1):
            writer.writerow({"rank": idx, **row})

    top_k = min(max(args.top_k, 1), len(rows))
    print(f"Compared {len(rows)} runs (skipped: {len(skipped)}).")
    print(f"Best by test_macro_f1: {rows[0]['file']}" if rows else "No valid runs parsed.")
    print(f"Saved JSON: {output_json}")
    print(f"Saved CSV: {output_csv}")
    print("\nTop runs:")
    for idx, row in enumerate(rows[:top_k], start=1):
        macro = row["test_macro_f1"]
        acc = row["test_accuracy"]
        print(
            f"{idx:>2}. macro_f1={macro} acc={acc} task={row['task']} file={Path(str(row['file'])).name}"
        )


if __name__ == "__main__":
    main()

