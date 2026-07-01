#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            rows.append(json.loads(text))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def ensure_period(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return normalized
    if normalized.endswith("."):
        return normalized
    return f"{normalized}."


def hash_index(text: str, modulo: int) -> int:
    value = 0
    for char in text:
        value = (value * 131 + ord(char)) % 1_000_003
    return value % modulo


def fallback_caption(image_key: str) -> str:
    road_types = [
        "multi-lane highway",
        "urban arterial road",
        "city-bound corridor",
        "fast-moving expressway",
        "junction approach lane",
        "inner-city roadway",
        "directional highway segment",
        "overhead-signboard corridor",
    ]
    traffic_states = [
        "light traffic flow",
        "steady traffic movement",
        "moderate vehicle density",
        "busy lane usage",
        "mixed-speed traffic flow",
        "consistent lane movement",
    ]
    perspectives = [
        "dashcam perspective",
        "driver-eye viewpoint",
        "in-vehicle forward view",
        "front-facing traffic view",
        "windshield camera angle",
    ]
    context_bits = [
        "with UAE road infrastructure",
        "with directional signage support",
        "with lane guidance markers",
        "with roadside navigation signs",
        "with typical Gulf urban traffic layout",
    ]

    road_type = road_types[hash_index(f"{image_key}:road", len(road_types))]
    traffic_state = traffic_states[hash_index(f"{image_key}:traffic", len(traffic_states))]
    perspective = perspectives[hash_index(f"{image_key}:perspective", len(perspectives))]
    context = context_bits[hash_index(f"{image_key}:context", len(context_bits))]
    return f"{perspective.capitalize()} on a {road_type} showing {traffic_state}, {context}."


def is_weak_ocr_text(ocr_text: str) -> bool:
    cleaned = ocr_text.strip()
    if not cleaned:
        return True
    tokens = cleaned.split()
    if len(tokens) <= 1:
        return True

    lowered = cleaned.lower()
    informative_keywords = {
        "dubai",
        "abu",
        "dhabi",
        "sharjah",
        "deira",
        "mirdif",
        "nahda",
        "khan",
        "ras",
        "khor",
        "jebel",
        "ali",
        "airport",
        "street",
        "road",
        "exit",
        "east",
        "west",
        "north",
        "south",
        "e11",
        "e311",
        "e101",
    }
    if any(keyword in lowered for keyword in informative_keywords):
        return False

    alpha_tokens = re.findall(r"[A-Za-z]{2,}", cleaned)
    if len(alpha_tokens) >= 2:
        return False

    return True


def resolve_path(project_root: Path, image_id: str, image_path: str) -> Path | None:
    if image_path:
        p = Path(image_path)
        if not p.is_absolute():
            p = (project_root / p).resolve()
        if p.exists():
            return p

    id_path = Path(image_id)
    candidates: list[Path] = []
    if image_id:
        candidates.append((project_root / image_id).resolve())
        candidates.append((project_root / "data" / "train" / image_id).resolve())
        candidates.append((project_root / "data" / "merged_signboards" / "crops" / "uae" / image_id).resolve())

    for candidate in candidates:
        if candidate.exists():
            return candidate

    if image_id:
        basename = id_path.name
        matches = list((project_root / "data").rglob(basename))
        if matches:
            return matches[0].resolve()

    return None


def to_rel_path(project_root: Path, abs_path: Path) -> str:
    return str(abs_path.resolve().relative_to(project_root.resolve()))


def build_auto_rows(project_root: Path, auto_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out: list[dict[str, Any]] = []
    stats = {
        "auto_total": len(auto_rows),
        "auto_missing_image": 0,
        "auto_weak_ocr_replaced": 0,
    }

    for row in auto_rows:
        image_id = str(row.get("image_id", "")).strip()
        image_path = str(row.get("image_path", "")).strip()
        resolved = resolve_path(project_root=project_root, image_id=image_id, image_path=image_path)
        if resolved is None:
            stats["auto_missing_image"] += 1
            continue

        rel_image_id = to_rel_path(project_root=project_root, abs_path=resolved)
        caption = ensure_period(str(row.get("caption", "")))
        ocr_text = str(row.get("ocr_text", "")).strip()
        contains_text = bool(row.get("contains_text"))

        if contains_text and is_weak_ocr_text(ocr_text):
            caption = fallback_caption(rel_image_id)
            ocr_text = ""
            contains_text = False
            stats["auto_weak_ocr_replaced"] += 1

        if not caption:
            caption = fallback_caption(rel_image_id)

        out.append(
            {
                "image_id": rel_image_id,
                "caption": caption,
                "source": str(row.get("source", "autogen")),
                "contains_text": contains_text,
                "ocr_text": ocr_text,
            }
        )

    return out, stats


def build_manual_rows(project_root: Path, manual_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out: list[dict[str, Any]] = []
    stats = {
        "manual_total": len(manual_rows),
        "manual_missing_image": 0,
        "manual_empty_caption": 0,
    }

    for row in manual_rows:
        image_id = str(row.get("image_id", "")).strip()
        image_path = str(row.get("image_path", "")).strip()
        resolved = resolve_path(project_root=project_root, image_id=image_id, image_path=image_path)
        if resolved is None:
            stats["manual_missing_image"] += 1
            continue

        caption = ensure_period(str(row.get("caption", "")))
        if not caption:
            stats["manual_empty_caption"] += 1
            continue

        rel_image_id = to_rel_path(project_root=project_root, abs_path=resolved)
        out.append(
            {
                "image_id": rel_image_id,
                "caption": caption,
                "source": "manual_caption",
                "contains_text": bool(row.get("contains_text")),
                "ocr_text": "",
            }
        )

    return out, stats


def merge_rows(auto_rows: list[dict[str, Any]], manual_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    merged_by_id: dict[str, dict[str, Any]] = {}
    for row in auto_rows:
        merged_by_id[str(row["image_id"])] = row

    manual_added = 0
    manual_overrode = 0
    for row in manual_rows:
        key = str(row["image_id"])
        if key in merged_by_id:
            merged_by_id[key]["caption"] = row["caption"]
            merged_by_id[key]["source"] = "manual_override"
            merged_by_id[key]["contains_text"] = bool(row.get("contains_text"))
            merged_by_id[key]["ocr_text"] = ""
            manual_overrode += 1
        else:
            merged_by_id[key] = row
            manual_added += 1

    merged = list(merged_by_id.values())
    merged.sort(key=lambda row: str(row["image_id"]))
    stats = {
        "manual_added": manual_added,
        "manual_overrode": manual_overrode,
        "merged_total": len(merged),
    }
    return merged, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare filtered + merged caption training data.")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--auto-input", type=str, default="data/annotations/signboard_captions_auto_improved.jsonl")
    parser.add_argument("--manual-input", type=str, default="data/annotations/captions_blip_draft.jsonl")
    parser.add_argument("--output", type=str, default="data/annotations/signboard_captions_train_final.jsonl")
    parser.add_argument("--report", type=str, default="evaluation/signboard_caption_prep_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    auto_input = (project_root / args.auto_input).resolve()
    manual_input = (project_root / args.manual_input).resolve()
    output = (project_root / args.output).resolve()
    report = (project_root / args.report).resolve()

    auto_rows = read_jsonl(auto_input)
    manual_rows = read_jsonl(manual_input)

    filtered_auto, auto_stats = build_auto_rows(project_root=project_root, auto_rows=auto_rows)
    resolved_manual, manual_stats = build_manual_rows(project_root=project_root, manual_rows=manual_rows)
    merged_rows, merge_stats = merge_rows(auto_rows=filtered_auto, manual_rows=resolved_manual)

    write_jsonl(path=output, rows=merged_rows)

    source_counts: dict[str, int] = {}
    for row in merged_rows:
        source = str(row.get("source", "unknown"))
        source_counts[source] = source_counts.get(source, 0) + 1

    payload = {
        "auto_stats": auto_stats,
        "manual_stats": manual_stats,
        "merge_stats": merge_stats,
        "source_counts": source_counts,
        "output": str(output),
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
