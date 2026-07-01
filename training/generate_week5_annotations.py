from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys

import numpy as np
import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.analyze_signboards import (
    CITY_MAP,
    classify_sign_type,
    find_direction_hints,
    find_routes,
    find_speed_limits,
)
from training.blip_car_details import KNOWN_BRANDS, detect_car_name, detect_plate

try:
    import easyocr
except Exception:  # pragma: no cover
    easyocr = None


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

PLACE_KEYWORDS = {
    "Burj Khalifa": ["burj khalifa", "burj-khalifa"],
    "Dubai Marina": ["marina"],
    "Palm Jumeirah": ["palm jumeirah", "palm island"],
    "Ain Dubai": ["ain dubai", "ferris wheel"],
    "Dubai Mall": ["dubai mall", "malls", "mall"],
    "Dubai Metro": ["metro", "train"],
}

KNOWN_BRANDS_SET = {b.lower() for b in KNOWN_BRANDS}


@dataclass
class ImageSignals:
    image_id: str
    caption_raw: str
    caption_make_hint: str
    ocr_text: list[str]
    scene_type: str
    contains_text: bool
    city: str
    place_hint: str
    vehicle_present: bool
    car_make: str
    plate_number: str
    sign_type: str
    routes: list[str]
    speed_limits: list[str]
    direction_hints: list[str]


class Week5AnnotationGenerator:
    def __init__(self, model_name: str, device: str, use_ocr_gpu: bool = False):
        self.device = device
        self.use_ocr_gpu = use_ocr_gpu

        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(device)
        self.model.eval()

        self.ocr_reader = None
        if easyocr is not None:
            reader_cls: Any = getattr(easyocr, "Reader", None)
            if reader_cls is not None:
                self.ocr_reader = reader_cls(["en", "ar"], gpu=use_ocr_gpu)

    def _blip_generate(self, image: Image.Image, prompt: str | None = None, max_new_tokens: int = 28) -> str:
        if prompt:
            inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        else:
            inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.processor.decode(out[0], skip_special_tokens=True).strip()

    def _ocr_tokens(self, image: Image.Image) -> list[str]:
        if self.ocr_reader is None:
            return []
        arr = np.array(image.convert("RGB"))
        raw = self.ocr_reader.readtext(arr, detail=0)
        return [str(x).strip() for x in raw if str(x).strip()]

    @staticmethod
    def _normalize_caption(text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        # Remove obvious repeated token patterns from noisy BLIP outputs.
        text = re.sub(r"(\b\w+\b)(\s+\1\b){3,}", r"\1", text, flags=re.IGNORECASE)
        if text and not text.endswith("."):
            text += "."
        return text

    @staticmethod
    def _infer_scene_type(caption: str, ocr_text: list[str], image_name: str) -> str:
        merged = f"{caption} {' '.join(ocr_text)} {image_name}".lower()
        if any(k in merged for k in ["highway", "road", "street", "traffic", "exit", "km/h"]):
            return "street"
        if any(k in merged for k in ["mall", "store", "shopping"]):
            return "retail"
        if any(k in merged for k in ["metro", "train", "station"]):
            return "transport"
        if any(k in merged for k in ["burj", "mosque", "heritage", "souq", "palm"]):
            return "landmark"
        return "urban_scene"

    @staticmethod
    def _infer_place_hint(caption: str, ocr_text: list[str], image_name: str) -> str:
        merged = f"{caption} {' '.join(ocr_text)} {image_name}".lower()
        for place, keywords in PLACE_KEYWORDS.items():
            if any(k in merged for k in keywords):
                return place
        return "unknown"

    @staticmethod
    def _infer_city(ocr_text: list[str], caption: str, image_name: str) -> str:
        merged = f"{' '.join(ocr_text)} {caption} {image_name}".lower()
        for key, city in CITY_MAP.items():
            if key.lower() in merged:
                return city
        return "unknown"

    @staticmethod
    def _vehicle_present(caption: str, image_name: str) -> bool:
        merged = f"{caption} {image_name}".lower()
        vehicle_words = ["car", "truck", "van", "bus", "vehicle", "taxi", "toyota", "nissan"]
        return any(w in merged for w in vehicle_words)

    def extract_signals(self, image_path: Path) -> ImageSignals:
        image = Image.open(image_path).convert("RGB")
        caption_raw = self._normalize_caption(self._blip_generate(image))
        caption_make_hint = self._blip_generate(image, prompt="the car make is", max_new_tokens=10)
        ocr_text = self._ocr_tokens(image)

        scene_type = self._infer_scene_type(caption_raw, ocr_text, image_path.name)
        place_hint = self._infer_place_hint(caption_raw, ocr_text, image_path.name)
        city = self._infer_city(ocr_text, caption_raw, image_path.name)
        vehicle_present = self._vehicle_present(caption_raw, image_path.name)

        routes = find_routes(ocr_text)
        speed_limits = find_speed_limits(ocr_text)
        direction_hints = find_direction_hints(ocr_text)
        sign_type = classify_sign_type(ocr_text)

        contains_text = len(ocr_text) > 0
        car_make = detect_car_name(caption_raw, caption_make_hint)
        if car_make.lower() not in KNOWN_BRANDS_SET:
            car_make = "unknown"
        plate_number = detect_plate(ocr_text)

        return ImageSignals(
            image_id=image_path.name,
            caption_raw=caption_raw,
            caption_make_hint=caption_make_hint,
            ocr_text=ocr_text,
            scene_type=scene_type,
            contains_text=contains_text,
            city=city,
            place_hint=place_hint,
            vehicle_present=vehicle_present,
            car_make=car_make,
            plate_number=plate_number,
            sign_type=sign_type,
            routes=routes,
            speed_limits=speed_limits,
            direction_hints=direction_hints,
        )

    @staticmethod
    def build_caption_row(signals: ImageSignals) -> dict[str, Any]:
        parts = [signals.caption_raw]
        if signals.city != "unknown":
            parts.append(f"City hint: {signals.city}.")
        if signals.place_hint != "unknown":
            parts.append(f"Place hint: {signals.place_hint}.")
        if signals.sign_type != "unknown" and signals.contains_text:
            parts.append(f"Road sign information appears visible ({signals.sign_type}).")
        if signals.vehicle_present and signals.plate_number != "unknown":
            parts.append(f"A visible plate candidate is {signals.plate_number}.")

        return {
            "image_id": signals.image_id,
            "caption": " ".join(parts).strip(),
            "language": "en",
            "scene_type": signals.scene_type,
            "location_tag": signals.city if signals.city != "unknown" else "uae_unknown",
            "contains_text": signals.contains_text,
            "source": "autogen_multitask:blip+ocr",
            "place_hint": signals.place_hint,
            "car_make": signals.car_make,
            "plate_candidate": signals.plate_number,
        }

    @staticmethod
    def build_vqa_rows(signals: ImageSignals) -> list[dict[str, Any]]:
        city_or_place = signals.city if signals.city != "unknown" else signals.place_hint
        if city_or_place == "unknown":
            city_or_place = "unknown"

        route_answer = ", ".join(signals.routes) if signals.routes else "none detected"
        speed_answer = ", ".join(signals.speed_limits) if signals.speed_limits else "not readable"

        return [
            {
                "image_id": signals.image_id,
                "question": "Is there a vehicle in the image?",
                "answer": "yes" if signals.vehicle_present else "no",
                "language": "en",
                "answer_type": "binary",
                "scene_type": signals.scene_type,
                "location_tag": signals.city if signals.city != "unknown" else "uae_unknown",
            },
            {
                "image_id": signals.image_id,
                "question": "Is road sign text visible (English or Arabic)?",
                "answer": "yes" if signals.contains_text else "no",
                "language": "en",
                "answer_type": "binary",
                "scene_type": signals.scene_type,
                "location_tag": signals.city if signals.city != "unknown" else "uae_unknown",
            },
            {
                "image_id": signals.image_id,
                "question": "What city or Dubai place is suggested by the scene?",
                "answer": city_or_place,
                "language": "en",
                "answer_type": "short_text",
                "scene_type": signals.scene_type,
                "location_tag": signals.city if signals.city != "unknown" else "uae_unknown",
            },
            {
                "image_id": signals.image_id,
                "question": "What is the visible number plate candidate?",
                "answer": signals.plate_number if signals.plate_number != "unknown" else "not readable",
                "language": "en",
                "answer_type": "short_text",
                "scene_type": signals.scene_type,
                "location_tag": signals.city if signals.city != "unknown" else "uae_unknown",
            },
            {
                "image_id": signals.image_id,
                "question": "Are any route code or speed details visible on signs?",
                "answer": f"routes: {route_answer}; speed: {speed_answer}",
                "language": "en",
                "answer_type": "short_text",
                "scene_type": signals.scene_type,
                "location_tag": signals.city if signals.city != "unknown" else "uae_unknown",
            },
        ]

    @staticmethod
    def build_explanation_rows(signals: ImageSignals) -> list[dict[str, Any]]:
        text_evidence = ", ".join(signals.ocr_text[:5]) if signals.ocr_text else "no OCR text detected"
        city_or_place = signals.city if signals.city != "unknown" else signals.place_hint
        if city_or_place == "unknown":
            city_or_place = "no clear city/place indicator"

        return [
            {
                "image_id": signals.image_id,
                "question": "How was the location context inferred?",
                "answer": city_or_place,
                "rationale": f"Caption and OCR cues were combined. OCR evidence: {text_evidence}.",
                "language": "en",
                "scene_type": signals.scene_type,
                "location_tag": signals.city if signals.city != "unknown" else "uae_unknown",
            },
            {
                "image_id": signals.image_id,
                "question": "How was vehicle/plate information inferred?",
                "answer": (
                    f"vehicle_present={signals.vehicle_present}, plate={signals.plate_number}, car_make={signals.car_make}"
                ),
                "rationale": "Vehicle words from BLIP caption and OCR plate-like strings were combined with heuristic checks.",
                "language": "en",
                "scene_type": signals.scene_type,
                "location_tag": signals.city if signals.city != "unknown" else "uae_unknown",
            },
        ]


def collect_images(images_dir: Path, max_images: int | None) -> list[Path]:
    paths = [p for p in sorted(images_dir.rglob("*")) if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    if max_images is not None:
        paths = paths[:max_images]
    return paths


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Week 5 captions/VQA/explanations with BLIP + OCR signals.")
    parser.add_argument("--images-dir", type=str, default="data/uae_images")
    parser.add_argument("--manifest", type=str, default="", help="Optional manifest JSONL that lists crop/image paths.")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--captions-out", type=str, default="data/annotations/captions_multitask_draft.jsonl")
    parser.add_argument("--vqa-out", type=str, default="data/annotations/vqa_multitask_draft.jsonl")
    parser.add_argument("--explanations-out", type=str, default="data/annotations/explanations_multitask_draft.jsonl")
    parser.add_argument("--model-name", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--ocr-gpu", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    max_images = None if args.max_images <= 0 else args.max_images

    project_root = Path(args.project_root).resolve()

    if args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.is_absolute():
            manifest_path = (project_root / manifest_path).resolve()
    else:
        images_dir = Path(args.images_dir)
        image_paths = collect_images(images_dir, max_images=max_images)
        if not image_paths:
            raise SystemExit(f"No images found in {images_dir}")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable. Falling back to CPU.")
        device = "cpu"

    print(f"Loading generator model: {args.model_name}")
    generator = Week5AnnotationGenerator(model_name=args.model_name, device=device, use_ocr_gpu=args.ocr_gpu)

    caption_rows: list[dict[str, Any]] = []
    vqa_rows: list[dict[str, Any]] = []
    explanation_rows: list[dict[str, Any]] = []

    for idx, image_path in enumerate(image_paths, start=1):
        signals = generator.extract_signals(image_path)
        caption_rows.append(generator.build_caption_row(signals))
    image_paths = collect_images(images_dir, max_images=max_images)
    if not image_paths:
        raise SystemExit(f"No images found in {images_dir}")
        return

    write_jsonl(Path(args.captions_out), caption_rows)
    write_jsonl(Path(args.vqa_out), vqa_rows)
    write_jsonl(Path(args.explanations_out), explanation_rows)

    print("Done.")
    print(f"Captions: {args.captions_out} ({len(caption_rows)} rows)")
    print(f"VQA: {args.vqa_out} ({len(vqa_rows)} rows)")
    print(f"Explanations: {args.explanations_out} ({len(explanation_rows)} rows)")


if __name__ == "__main__":
    main()





