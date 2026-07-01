#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm
import torch

from minivision_core.api import caption_with_debug, load_minivision
from training.ocr_injection import OCRInjector


def detect_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def choose_ocr_text(row: dict[str, Any], prefer_mode: str) -> str:
    if prefer_mode == "exact":
        preferred = str(row.get("cleaned_exact", "")).strip()
        fallback = str(row.get("cleaned_concise", "")).strip()
    else:
        preferred = str(row.get("cleaned_concise", "")).strip()
        fallback = str(row.get("cleaned_exact", "")).strip()
    raw = str(row.get("raw", "")).strip()
    if preferred:
        return preferred
    if fallback:
        return fallback
    return raw


def build_ocr_map(cache_path: Path, prefer_mode: str) -> dict[str, str]:
    rows = load_jsonl_rows(cache_path)
    ocr_map: dict[str, str] = {}
    for row in rows:
        image_name = str(row.get("image", "")).strip()
        if not image_name:
            continue
        ocr_map[image_name] = choose_ocr_text(row, prefer_mode)
    return ocr_map


def list_images(images_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sorted(path for path in images_dir.iterdir() if path.suffix.lower() in exts and path.is_file())


def has_route_token(text: str) -> bool:
    return bool(re.search(r"\bE\d{2,3}\b", text))


def is_weak_caption(text: str) -> bool:
    normalized = " ".join(text.lower().strip().split())
    weak_patterns = {
        "",
        "a scene.",
        "a road.",
        "a street.",
        "a highway.",
        "a sunny road scene.",
        "a road with traffic.",
        "traffic scene.",
        "a vehicle.",
        "a car.",
        "traffic flow on road.",
        "traffic on a busy road.",
        "city traffic scene.",
        "a road in city center.",
    }
    if normalized in weak_patterns:
        return True
    tokens = re.findall(r"[a-z0-9]+", normalized)
    has_strong_anchor = any(
        key in normalized
        for key in ["towards ", "near signs for ", "uae", "dubai", "abu dhabi", "sharjah", "ajman"]
    ) or has_route_token(normalized)
    if len(tokens) <= 5 and not has_strong_anchor:
        return True
    return False


def build_grounded_fallback_caption(ocr_text: str) -> str:
    hints = OCRInjector.extract_location_entities(ocr_text)
    route_code = str(hints.get("route_code", "")).strip().upper()
    destinations = [str(item).strip() for item in hints.get("destinations", []) if str(item).strip()]
    city = str(hints.get("city", "")).strip()

    if route_code and destinations:
        return f"Vehicle on {route_code} towards {', '.join(destinations[:2])} on a UAE roadway."
    if route_code:
        return f"Vehicle traveling on {route_code} in a UAE road corridor."
    if destinations:
        return f"Traffic scene near signs for {', '.join(destinations[:2])} in the UAE."
    if city:
        return f"Road traffic scene in {city}, UAE."

    keywords = OCRInjector.extract_keywords(ocr_text, max_tokens=4)
    if keywords:
        return f"UAE road scene near visible sign text: {', '.join(keywords)}."
    return "UAE road traffic scene."


def extract_subject(caption_text: str) -> str:
    lowered = caption_text.lower()
    if "truck" in lowered:
        return "A truck"
    if "bus" in lowered:
        return "A bus"
    if "traffic" in lowered:
        return "Traffic flow"
    if "vehicle" in lowered:
        return "A vehicle"
    if "car" in lowered:
        return "A car"
    return "A vehicle"


def normalize_caption_with_ocr(caption_text: str, ocr_text: str) -> tuple[str, bool]:
    hints = OCRInjector.extract_location_entities(ocr_text)
    route_code = str(hints.get("route_code", "")).strip().upper()
    destinations = [str(item).strip() for item in hints.get("destinations", []) if str(item).strip()]
    city = str(hints.get("city", "")).strip()
    subject = extract_subject(caption_text)

    has_route_in_caption = has_route_token(caption_text)
    has_route_or_dest = bool(route_code) or bool(destinations)

    if not has_route_or_dest and has_route_in_caption:
        return f"{subject} on a UAE roadway.", True

    if route_code:
        out = f"{subject} on {route_code}"
        if destinations:
            out += f" towards {', '.join(destinations[:2])}"
        if city and city.lower() not in out.lower():
            out += f" in {city}, UAE"
        return out.rstrip(".") + ".", True

    if destinations:
        out = f"{subject} towards {', '.join(destinations[:2])} on a UAE roadway"
        if city and city.lower() not in out.lower():
            out += f" in {city}"
        return out.rstrip(".") + ".", True

    return caption_text, False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate strong UAE-grounded captions with checkpoint + OCR.")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--images-dir", type=str, default="data/train")
    parser.add_argument("--ocr-cache", type=str, default="evaluation/ocr_cache_signboards_full_v2.jsonl")
    parser.add_argument("--checkpoint", type=str, default="models/checkpoints/minivision_caption_signboard_lr5e5.pt")
    parser.add_argument("--output", type=str, default="data/annotations/signboard_captions_inference_strong.jsonl")
    parser.add_argument("--report", type=str, default="evaluation/signboard_captions_inference_strong_report.json")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--ocr-style", type=str, default="exact", choices=["exact", "concise"])
    parser.add_argument("--rewriter-provider", type=str, default="rule", choices=["none", "rule", "ollama"])
    parser.add_argument("--rewriter-model", type=str, default="")
    parser.add_argument("--strict-grounding", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).resolve()
    images_dir = (root / args.images_dir).resolve()
    ocr_cache = (root / args.ocr_cache).resolve()
    checkpoint = (root / args.checkpoint).resolve()
    output_path = (root / args.output).resolve()
    report_path = (root / args.report).resolve()
    device = detect_device(args.device)

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not ocr_cache.exists():
        raise FileNotFoundError(f"OCR cache not found: {ocr_cache}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Caption checkpoint not found: {checkpoint}")

    ocr_map = build_ocr_map(ocr_cache, args.ocr_style)
    image_paths = list_images(images_dir)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise RuntimeError(f"No images found in {images_dir}")

    model = load_minivision(
        device=device,
        caption_checkpoint=str(checkpoint),
        safety_checkpoint=None,
    )

    rows: list[dict[str, Any]] = []
    stats_total = 0
    stats_ocr_nonempty = 0
    stats_route_mentions = 0
    stats_towards_mentions = 0
    stats_sign_mentions = 0
    stats_ocr_mention_rates: list[float] = []
    stats_rule_rewriter_used = 0
    stats_fallback_rewrites = 0
    stats_ocr_normalized = 0

    for image_path in tqdm(image_paths, desc="Strong caption generation"):
        image_name = image_path.name
        ocr_text = ocr_map.get(image_name, "")

        with Image.open(image_path).convert("RGB") as image:
            result = caption_with_debug(
                model=model,
                image=image,
                ocr_text=ocr_text,
                auto_extract_ocr=False,
                ocr_caption_style=args.ocr_style,
                rewriter_provider=args.rewriter_provider,
                rewriter_model=args.rewriter_model or None,
                strict_grounding=bool(args.strict_grounding),
            )

        caption_text = str(result.get("caption", "")).strip()
        ocr_used = str(result.get("ocr_text_used", "")).strip()
        rewrite_debug = result.get("rewrite_debug", {})
        if is_weak_caption(caption_text):
            caption_text = build_grounded_fallback_caption(ocr_used or ocr_text)
            stats_fallback_rewrites += 1
        caption_text, normalized = normalize_caption_with_ocr(caption_text, ocr_used or ocr_text)
        if normalized:
            stats_ocr_normalized += 1
        mention_rate = OCRInjector.compute_ocr_mention_rate(caption_text, ocr_used)

        row = {
            "image_id": image_name,
            "image_path": str(Path(args.images_dir) / image_name),
            "caption": caption_text,
            "ocr_text_used": ocr_used,
            "ocr_mention_rate": mention_rate,
            "source": "checkpoint_inference_uae_grounded",
            "checkpoint": str(checkpoint),
            "rewrite_debug": rewrite_debug,
        }
        rows.append(row)

        stats_total += 1
        if ocr_used:
            stats_ocr_nonempty += 1
        if has_route_token(caption_text):
            stats_route_mentions += 1
        if "towards " in caption_text.lower():
            stats_towards_mentions += 1
        if "near signs for " in caption_text.lower():
            stats_sign_mentions += 1
        if isinstance(rewrite_debug, dict) and rewrite_debug.get("rewriter_used") == "rule":
            stats_rule_rewriter_used += 1
        stats_ocr_mention_rates.append(float(mention_rate))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    avg_mention = (
        sum(stats_ocr_mention_rates) / len(stats_ocr_mention_rates)
        if stats_ocr_mention_rates
        else 0.0
    )

    report = {
        "device": device,
        "images_dir": str(images_dir),
        "ocr_cache": str(ocr_cache),
        "checkpoint": str(checkpoint),
        "output": str(output_path),
        "total_images": stats_total,
        "ocr_nonempty_rows": stats_ocr_nonempty,
        "route_mentions": stats_route_mentions,
        "towards_mentions": stats_towards_mentions,
        "sign_mentions": stats_sign_mentions,
        "rule_rewriter_used_rows": stats_rule_rewriter_used,
        "fallback_rewrites_applied": stats_fallback_rewrites,
        "ocr_normalized_rows": stats_ocr_normalized,
        "avg_ocr_mention_rate": avg_mention,
        "ocr_style": args.ocr_style,
        "rewriter_provider": args.rewriter_provider,
        "strict_grounding": bool(args.strict_grounding),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
