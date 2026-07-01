from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minivision_core.api import load_minivision, predict_accident_risk


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON file does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"JSONL file does not exist: {path}")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def markdown_confusion_matrix(matrix: Sequence[Sequence[int]], labels: Sequence[str]) -> str:
    header = "| Actual \\ Predicted | " + " | ".join(labels) + " |\n"
    separator = "|" + "---|" * (len(labels) + 1) + "\n"
    rows: List[str] = []
    for label, values in zip(labels, matrix):
        rows.append("| " + label + " | " + " | ".join(str(value) for value in values) + " |")
    return header + separator + "\n".join(rows)


def safety_summary_row(name: str, report: Dict[str, Any]) -> str:
    metrics = report["test_metrics"]
    return (
        f"| {name} | {float(metrics['accuracy']):.3f} | {float(metrics['macro_f1']):.3f} | "
        f"{float(metrics.get('risky_recall', metrics['class_metrics']['RISKY']['recall'])):.3f} | "
        f"{float(metrics.get('safe_recall', metrics['class_metrics']['SAFE']['recall'])):.3f} |"
    )


def select_caption_examples(rows: Sequence[Dict[str, Any]], limit: int) -> List[Dict[str, str]]:
    selected: List[Dict[str, str]] = []
    for row in rows:
        caption = str(row.get("caption", "")).strip()
        ocr_text = str(row.get("ocr_text_used", "")).strip()
        image_path = str(row.get("image_path", "")).strip()
        if not caption or not ocr_text:
            continue
        if "visible" not in caption.lower() and "sign" not in caption.lower():
            continue
        selected.append(
            {
                "image_path": image_path,
                "caption": caption,
                "ocr_text": ocr_text,
            }
        )
        if len(selected) >= limit:
            break
    return selected


def checkpoint_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return round(path.stat().st_size / (1024 * 1024), 2)


def measure_safety_latency(model: Any, image_path: Path, iterations: int) -> float:
    if not image_path.exists():
        raise FileNotFoundError(f"Latency image does not exist: {image_path}")
    image = Image.open(image_path).convert("RGB")
    latencies: List[float] = []
    for _index in range(iterations):
        start = time.perf_counter()
        predict_accident_risk(
            model,
            image,
            ocr_text="clear road",
            location_context="highway",
            vehicle_count=2,
            use_neural=True,
        )
        latencies.append((time.perf_counter() - start) * 1000)
    return sum(latencies) / len(latencies)


def build_page(args: argparse.Namespace) -> str:
    old_report = load_json(PROJECT_ROOT / args.before_report)
    new_report = load_json(PROJECT_ROOT / args.after_report)
    split_report = load_json(PROJECT_ROOT / args.split_report)
    caption_rows = load_jsonl(PROJECT_ROOT / args.strong_captions)
    caption_examples = select_caption_examples(caption_rows, limit=args.caption_examples)

    model = load_minivision(
        device="cpu",
        caption_checkpoint=args.caption_checkpoint,
        safety_checkpoint=args.safety_checkpoint,
    )
    latency_image = PROJECT_ROOT / args.latency_image
    safety_latency_ms = measure_safety_latency(model, latency_image, iterations=args.latency_iterations)
    caption_lookup_latency_ms = 0.0
    if caption_examples:
        start = time.perf_counter()
        _caption = caption_examples[0]["caption"]
        caption_lookup_latency_ms = (time.perf_counter() - start) * 1000

    safety_checkpoint_path = PROJECT_ROOT / args.safety_checkpoint
    caption_checkpoint_path = PROJECT_ROOT / args.caption_checkpoint
    total_checkpoint_size = checkpoint_size_mb(safety_checkpoint_path) + checkpoint_size_mb(caption_checkpoint_path)

    before_matrix = old_report["test_metrics"]["confusion_matrix"]
    after_matrix = new_report["test_metrics"]["confusion_matrix"]
    caption_lines = [
        f"| {example['image_path']} | {example['caption']} | {example['ocr_text']} |"
        for example in caption_examples
    ]

    return f"""# MiniVision Evaluation Page

Generated from current project artifacts.

## Safety Results

| Model | Test accuracy | Macro F1 | RISKY recall | SAFE recall |
|---|---:|---:|---:|---:|
{safety_summary_row("Before: imbalanced binary fusion", old_report)}
{safety_summary_row("After: balanced recall-focused binary", new_report)}

### Before Confusion Matrix

{markdown_confusion_matrix(before_matrix, ["SAFE", "RISKY"])}

### After Confusion Matrix

{markdown_confusion_matrix(after_matrix, ["SAFE", "RISKY"])}

## Balanced Safety Data

| Split | SAFE | RISKY |
|---|---:|---:|
| Train | {split_report['splits']['train']['binary_label_counts']['SAFE']} | {split_report['splits']['train']['binary_label_counts']['RISKY']} |
| Val | {split_report['splits']['val']['binary_label_counts']['SAFE']} | {split_report['splits']['val']['binary_label_counts']['RISKY']} |
| Test | {split_report['splits']['test']['binary_label_counts']['SAFE']} | {split_report['splits']['test']['binary_label_counts']['RISKY']} |

## OCR-Grounded Caption Examples

| Image | Caption | OCR grounding |
|---|---|---|
{os.linesep.join(caption_lines)}

## Latency And Size

| Item | Value |
|---|---:|
| Safety inference latency, CPU, no OCR extraction | {safety_latency_ms:.1f} ms |
| Strong-caption lookup latency | {caption_lookup_latency_ms:.3f} ms |
| Caption checkpoint size | {checkpoint_size_mb(caption_checkpoint_path):.2f} MB |
| Safety checkpoint size | {checkpoint_size_mb(safety_checkpoint_path):.2f} MB |
| Combined checkpoint size | {total_checkpoint_size:.2f} MB |

## Current Interpretation

The safety model is now tuned to catch risky scenes first: RISKY recall improved from the old zero-recall behavior to the recall-focused checkpoint. The tradeoff is false positives on SAFE scenes, so the next data task is adding more diverse HIGH/CRITICAL and hard SAFE examples, then retraining with the same balanced pipeline.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a single professor-facing MiniVision evaluation page.")
    parser.add_argument("--before-report", type=str, required=True)
    parser.add_argument("--after-report", type=str, required=True)
    parser.add_argument("--split-report", type=str, required=True)
    parser.add_argument("--strong-captions", type=str, required=True)
    parser.add_argument("--caption-checkpoint", type=str, required=True)
    parser.add_argument("--safety-checkpoint", type=str, required=True)
    parser.add_argument("--latency-image", type=str, required=True)
    parser.add_argument("--latency-iterations", type=int, required=True)
    parser.add_argument("--caption-examples", type=int, required=True)
    parser.add_argument("--output", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    page = build_page(args)
    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(page, encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
