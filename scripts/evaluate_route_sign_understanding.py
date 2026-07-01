from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minivision_core.api import understand_route_sign


ANNOTATION_PATH = PROJECT_ROOT / "data/annotations/signboard_captions_inference_strong.jsonl"
REPORT_PATH = PROJECT_ROOT / "evaluation/route_sign_understanding_report.json"
EXAMPLES_PATH = PROJECT_ROOT / "evaluation/route_sign_understanding_examples.jsonl"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _percentage(count: int, total: int) -> float:
    if total == 0:
        return 0.0
    return round((count / total) * 100.0, 2)


def main() -> None:
    records = _read_jsonl(ANNOTATION_PATH)
    evaluated: list[dict[str, Any]] = []
    route_counter: Counter[str] = Counter()
    destination_counter: Counter[str] = Counter()
    direction_counter: Counter[str] = Counter()

    for record in records:
        ocr_text = str(record.get("ocr_text_used", "")).strip()
        result = understand_route_sign(ocr_text)
        route = str(result["detected_route"])
        destinations = [str(item) for item in result["destinations"]]
        direction = str(result["direction"])
        if route:
            route_counter[route] += 1
        for destination in destinations:
            destination_counter[destination] += 1
        if direction:
            direction_counter[direction] += 1
        evaluated.append(
            {
                "image_id": record.get("image_id"),
                "ocr_text_used": ocr_text,
                "caption": record.get("caption"),
                "route_sign_understanding": result,
            }
        )

    total = len(evaluated)
    route_detected = sum(1 for item in evaluated if item["route_sign_understanding"]["detected_route"])
    destination_detected = sum(1 for item in evaluated if item["route_sign_understanding"]["destinations"])
    direction_detected = sum(1 for item in evaluated if item["route_sign_understanding"]["direction"])
    instruction_detected = sum(1 for item in evaluated if item["route_sign_understanding"]["exit_or_lane_instruction"])
    context_generated = sum(
        1
        for item in evaluated
        if "No reliable" not in str(item["route_sign_understanding"]["concise_driving_context"])
    )
    average_confidence = (
        round(
            sum(float(item["route_sign_understanding"]["confidence"]) for item in evaluated) / total,
            4,
        )
        if total
        else 0.0
    )
    report = {
        "module": "Route Sign Understanding",
        "description": "Deterministic OCR-to-semantics parser for UAE road-sign routes, destinations, directions, and driving context.",
        "dataset": str(ANNOTATION_PATH.relative_to(PROJECT_ROOT)),
        "total_examples": total,
        "route_detected_percent": _percentage(route_detected, total),
        "destination_detected_percent": _percentage(destination_detected, total),
        "direction_detected_percent": _percentage(direction_detected, total),
        "instruction_detected_percent": _percentage(instruction_detected, total),
        "context_generated_percent": _percentage(context_generated, total),
        "average_confidence": average_confidence,
        "top_routes": route_counter.most_common(10),
        "top_destinations": destination_counter.most_common(10),
        "top_directions": direction_counter.most_common(10),
    }
    strong_examples = [
        item
        for item in evaluated
        if item["route_sign_understanding"]["destinations"]
        or item["route_sign_understanding"]["detected_route"]
    ][:30]
    _write_json(REPORT_PATH, report)
    _write_jsonl(EXAMPLES_PATH, strong_examples)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
