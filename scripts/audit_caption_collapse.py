#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from minivision_core.api import _normalize_ocr_to_english, _rewrite_caption_rule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit OCR-to-caption collapse patterns.")
    parser.add_argument(
        "--predictions",
        type=str,
        default="data/annotations/signboard_captions_inference_strong.jsonl",
        help="Prediction JSONL to audit.",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="evaluation/caption_collapse_audit_report.json",
        help="Audit summary JSON output path.",
    )
    parser.add_argument(
        "--output-rows",
        type=str,
        default="evaluation/caption_collapse_audit_rows.jsonl",
        help="Per-row flagged details JSONL.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=100,
        help="Max flagged rows to include in samples section of report.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def is_generic_caption(caption_text: str) -> bool:
    normalized = " ".join(str(caption_text).lower().strip().split())
    weak_patterns = {
        "",
        "uae road traffic scene.",
        "traffic scene.",
        "uae road scene.",
        "road scene.",
        "a road scene.",
        "a road.",
        "a scene.",
        "a car on road.",
    }
    if normalized in weak_patterns:
        return True
    return normalized.startswith("uae road traffic scene")


def tokenize_alpha(text: str) -> list[str]:
    return re.findall(r"[a-z]+", str(text).lower())


def get_place_like_ocr_tokens(ocr_text: str) -> list[str]:
    raw_tokens = tokenize_alpha(ocr_text)
    stop = {
        "to",
        "for",
        "the",
        "and",
        "road",
        "street",
        "st",
        "rd",
        "north",
        "south",
        "east",
        "west",
        "exit",
        "km",
        "kmh",
        "am",
        "pm",
    }
    kept: list[str] = []
    seen: set[str] = set()
    for token in raw_tokens:
        if len(token) < 3:
            continue
        if token in stop:
            continue
        if token in seen:
            continue
        seen.add(token)
        kept.append(token)
    return kept


def main() -> None:
    args = parse_args()
    predictions_path = Path(args.predictions).resolve()
    report_path = Path(args.output_report).resolve()
    rows_path = Path(args.output_rows).resolve()

    rows = load_jsonl(predictions_path)
    flagged_rows: list[dict[str, Any]] = []
    collapse_token_counter: Counter[str] = Counter()
    missing_ocr_token_counter: Counter[str] = Counter()
    single_sign_pattern = re.compile(r"near signs for ([A-Za-z]+)\.$")

    total_ocr_nonempty = 0
    generic_with_ocr = 0
    single_token_sign = 0

    for row in rows:
        image_id = str(row.get("image_id", "")).strip()
        caption = str(row.get("caption", "")).strip()
        ocr_text = str(row.get("ocr_text_used", "")).strip()
        if not ocr_text:
            continue
        total_ocr_nonempty += 1

        caption_tokens = set(tokenize_alpha(caption))
        ocr_candidates = get_place_like_ocr_tokens(ocr_text)
        missing_tokens = [token for token in ocr_candidates if token not in caption_tokens]
        normalized_ocr_text = _normalize_ocr_to_english(ocr_text, max_tokens=40)
        normalized_ocr_candidates = get_place_like_ocr_tokens(normalized_ocr_text)
        normalized_missing_tokens = [
            token for token in normalized_ocr_candidates if token not in caption_tokens
        ]

        m = single_sign_pattern.search(caption)
        is_single_sign = bool(m)
        if is_single_sign:
            single_token_sign += 1
            collapse_token_counter[m.group(1).lower()] += 1

        is_generic = is_generic_caption(caption)
        if is_generic:
            generic_with_ocr += 1

        should_flag = is_generic or is_single_sign
        if should_flag:
            rewritten = _rewrite_caption_rule(caption, ocr_text)
            flagged = {
                "image_id": image_id,
                "caption": caption,
                "ocr_text_used": ocr_text,
                "ocr_text_normalized": normalized_ocr_text,
                "flag_generic_with_ocr": is_generic,
                "flag_single_token_sign": is_single_sign,
                "missing_ocr_tokens": missing_tokens[:8],
                "normalized_missing_ocr_tokens": normalized_missing_tokens[:8],
                "suggested_rewrite": rewritten,
            }
            flagged_rows.append(flagged)
            for token in normalized_missing_tokens:
                missing_ocr_token_counter[token] += 1

    report = {
        "predictions": str(predictions_path),
        "total_rows": len(rows),
        "ocr_nonempty_rows": total_ocr_nonempty,
        "flagged_rows": len(flagged_rows),
        "generic_with_ocr_rows": generic_with_ocr,
        "single_token_sign_rows": single_token_sign,
        "top_collapsed_caption_tokens": collapse_token_counter.most_common(30),
        "top_missing_ocr_tokens": missing_ocr_token_counter.most_common(50),
        "sample_flagged_rows": flagged_rows[: max(args.max_samples, 0)],
        "output_rows": str(rows_path),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with rows_path.open("w", encoding="utf-8") as handle:
        for item in flagged_rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
