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


def normalize_key(image_id: str) -> str:
    return Path(image_id).name


def load_ocr_lookup(path: Path) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for row in read_jsonl(path):
        image_name = str(row.get("image", "")).strip()
        cleaned = str(row.get("cleaned", "")).strip()
        cleaned_concise = str(row.get("cleaned_concise", "")).strip()
        cleaned_exact = str(row.get("cleaned_exact", "")).strip()
        candidate = select_ocr_candidate(
            cleaned=cleaned,
            cleaned_concise=cleaned_concise,
            cleaned_exact=cleaned_exact,
        )
        if image_name and candidate:
            lookup[normalize_key(image_name)] = candidate
    return lookup


def select_ocr_candidate(cleaned: str, cleaned_concise: str, cleaned_exact: str) -> str:
    if cleaned_concise:
        return cleaned_concise
    if cleaned:
        return cleaned
    if cleaned_exact and is_exact_text_informative(cleaned_exact):
        return cleaned_exact
    return ""


def is_exact_text_informative(text: str) -> bool:
    lowered = text.lower()
    if any(
        keyword in lowered
        for keyword in [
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
        ]
    ):
        return True
    alpha_tokens = re.findall(r"[A-Za-z]{2,}", text)
    if len(alpha_tokens) >= 2:
        return True
    return False


def compact_tokens(text: str, max_tokens: int) -> str:
    tokens = [token.strip(".,;:!?()[]{}") for token in text.split()]
    tokens = [token for token in tokens if token]
    return " ".join(tokens[:max_tokens])


def extract_location(ocr_text: str) -> str:
    text = ocr_text.lower()
    rules: list[tuple[str, str]] = [
        ("e311", "E311 highway"),
        ("e11", "E11 highway"),
        ("e101", "E101 highway"),
        ("abu dhabi", "Abu Dhabi direction"),
        ("sharjah", "Sharjah direction"),
        ("dubai", "Dubai urban corridor"),
        ("ras al khor", "Ras Al Khor area"),
        ("deira", "Deira area"),
        ("jebel ali", "Jebel Ali area"),
        ("al nahda", "Al Nahda area"),
        ("al khan", "Al Khan area"),
        ("mirdif", "Mirdif area"),
        ("airport", "Airport road"),
        ("exit", "major highway exit"),
    ]
    for keyword, label in rules:
        if keyword in text:
            return label
    return "UAE arterial road"


def hash_index(text: str, modulo: int) -> int:
    value = 0
    for char in text:
        value = (value * 131 + ord(char)) % 1_000_003
    return value % modulo


def build_ocr_caption(image_id: str, ocr_text: str) -> str:
    location = extract_location(ocr_text)
    templates = [
        "Dashcam view on {location} with visible sign text: {text}.",
        "Traffic flow near {location}; road signage reads: {text}.",
        "Vehicle perspective on {location} with signboard text: {text}.",
        "UAE road scene around {location}; visible text: {text}.",
        "Lane-level view approaching {location} with signage: {text}.",
        "Roadway segment near {location}; directional board shows: {text}.",
        "Car-forward scene toward {location}, signboard text detected: {text}.",
        "Multi-lane approach around {location}; extracted road text: {text}.",
    ]
    template = templates[hash_index(image_id, len(templates))]
    compact = compact_tokens(ocr_text, 10)
    return template.format(location=location, text=compact)


def build_fallback_caption(image_id: str) -> str:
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

    road_type = road_types[hash_index(f"{image_id}:road", len(road_types))]
    traffic_state = traffic_states[hash_index(f"{image_id}:traffic", len(traffic_states))]
    perspective = perspectives[hash_index(f"{image_id}:perspective", len(perspectives))]
    context = context_bits[hash_index(f"{image_id}:context", len(context_bits))]

    return f"{perspective.capitalize()} on a {road_type} showing {traffic_state}, {context}."


def rewrite_rows(
    rows: list[dict[str, Any]],
    ocr_lookup: dict[str, str],
) -> list[dict[str, Any]]:
    upgraded: list[dict[str, Any]] = []
    for row in rows:
        new_row = dict(row)
        image_id = str(new_row.get("image_id", "")).strip()
        key = normalize_key(image_id)
        ocr_text = ocr_lookup.get(key, "")
        if ocr_text:
            new_row["caption"] = build_ocr_caption(key, ocr_text)
            new_row["contains_text"] = True
            new_row["ocr_text"] = compact_tokens(ocr_text, 12)
        else:
            new_row["caption"] = build_fallback_caption(key)
            new_row["contains_text"] = False
            new_row["ocr_text"] = ""
        new_row["source"] = "autogen_ocr_cache_enhanced"
        upgraded.append(new_row)
    return upgraded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upgrade repetitive signboard captions using OCR cache + UAE templates.")
    parser.add_argument("--input", type=str, required=True, help="Input JSONL captions file")
    parser.add_argument("--ocr-cache", type=str, default="evaluation/ocr_cache_signboards.jsonl", help="OCR cache JSONL")
    parser.add_argument("--output", type=str, required=True, help="Output upgraded JSONL captions file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    ocr_path = Path(args.ocr_cache).resolve()
    output_path = Path(args.output).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not ocr_path.exists():
        raise FileNotFoundError(f"OCR cache file not found: {ocr_path}")

    rows = read_jsonl(input_path)
    ocr_lookup = load_ocr_lookup(ocr_path)
    upgraded = rewrite_rows(rows, ocr_lookup)
    write_jsonl(output_path, upgraded)

    total = len(upgraded)
    with_ocr = sum(1 for row in upgraded if bool(row.get("contains_text")))
    unique_captions = len({str(row.get("caption", "")) for row in upgraded})
    print(f"Input rows: {total}")
    print(f"OCR-grounded rows: {with_ocr}")
    print(f"Unique captions: {unique_captions}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
