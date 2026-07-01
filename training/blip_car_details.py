from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

try:
    import easyocr
except Exception:  # pragma: no cover
    easyocr = None


UAE_CITY_MAP = {
    "dubai": "Dubai",
    "abu dhabi": "Abu Dhabi",
    "sharjah": "Sharjah",
    "ajman": "Ajman",
    "umm al quwain": "Umm Al Quwain",
    "ras al khaimah": "Ras Al Khaimah",
    "fujairah": "Fujairah",
    "دبي": "Dubai",
    "ابوظبي": "Abu Dhabi",
    "أبوظبي": "Abu Dhabi",
    "الشارقة": "Sharjah",
    "عجمان": "Ajman",
    "أم القيوين": "Umm Al Quwain",
    "رأس الخيمة": "Ras Al Khaimah",
    "الفجيرة": "Fujairah",
}

KNOWN_BRANDS = [
    "toyota",
    "nissan",
    "honda",
    "hyundai",
    "kia",
    "ford",
    "chevrolet",
    "bmw",
    "mercedes",
    "audi",
    "lexus",
    "mitsubishi",
    "volkswagen",
    "tesla",
    "mazda",
    "jeep",
    "porsche",
    "land rover",
    "renault",
    "peugeot",
]


@dataclass
class CarDetailsResult:
    image_id: str
    caption: str
    car_name: str
    plate_number: str
    city: str
    ocr_text: list[str]


def load_blip(model_name: str, device: str) -> tuple[BlipProcessor, torch.nn.Module]:
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name).to(device)
    model.eval()
    return processor, model


def blip_generate(
    image: Image.Image,
    processor: BlipProcessor,
    model: torch.nn.Module,
    device: str,
    prompt: str | None = None,
    max_new_tokens: int = 30,
) -> str:
    if prompt:
        inputs = processor(images=image, text=prompt, return_tensors="pt")
    else:
        inputs = processor(images=image, return_tensors="pt")

    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return processor.decode(output_ids[0], skip_special_tokens=True).strip()


def run_easyocr(image: Image.Image, use_gpu: bool = False) -> list[str]:
    if easyocr is None:
        return []

    # OCR is optional; returning [] keeps pipeline working even without OCR dependency.
    reader_cls: Any = getattr(easyocr, "Reader", None)
    if reader_cls is None:
        return []
    reader = reader_cls(["en", "ar"], gpu=use_gpu)
    arr = np.array(image.convert("RGB"))
    raw = reader.readtext(arr, detail=0)
    return [str(x).strip() for x in raw if str(x).strip()]


def detect_city(ocr_tokens: list[str]) -> str:
    joined = " ".join(ocr_tokens).lower()
    for key, canonical in UAE_CITY_MAP.items():
        if key.lower() in joined:
            return canonical
    return "unknown"


def detect_plate(ocr_tokens: list[str]) -> str:
    candidates: list[str] = []
    for token in ocr_tokens:
        cleaned = re.sub(r"[^A-Za-z0-9\u0600-\u06FF]", "", token)
        if len(cleaned) < 4:
            continue
        if re.search(r"\d", cleaned):
            candidates.append(cleaned)

    if not candidates:
        return "unknown"

    # Prefer plausible compact plate-like strings.
    candidates = sorted(candidates, key=lambda x: abs(len(x) - 7))
    return candidates[0]


def detect_car_name(caption: str, make_hint_text: str) -> str:
    merged = f"{caption} {make_hint_text}".lower()
    for brand in KNOWN_BRANDS:
        if brand in merged:
            return brand.title()

    # Fallback: capture simple noun phrase after "a" if possible.
    m = re.search(r"\ba\s+([a-z]+\s*[a-z]*)", caption.lower())
    if m:
        guess = m.group(1).strip()
        if guess:
            return guess.title()

    return "unknown"


def analyze_car_image(
    image_path: Path,
    model_name: str = "Salesforce/blip-image-captioning-base",
    device: str = "cpu",
    use_ocr_gpu: bool = False,
) -> CarDetailsResult:
    image = Image.open(image_path).convert("RGB")

    processor, model = load_blip(model_name=model_name, device=device)

    caption = blip_generate(image, processor, model, device=device)
    make_hint = blip_generate(
        image,
        processor,
        model,
        device=device,
        prompt="the car make is",
        max_new_tokens=12,
    )

    ocr_tokens = run_easyocr(image, use_gpu=use_ocr_gpu)
    city = detect_city(ocr_tokens)
    plate_number = detect_plate(ocr_tokens)
    car_name = detect_car_name(caption=caption, make_hint_text=make_hint)

    return CarDetailsResult(
        image_id=image_path.name,
        caption=caption,
        car_name=car_name,
        plate_number=plate_number,
        city=city,
        ocr_text=ocr_tokens,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate car details from image using BLIP + OCR.")
    parser.add_argument("--image", type=str, default="data/uae_images/carimage.jpg")
    parser.add_argument("--model-name", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--ocr-gpu", action="store_true")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable. Falling back to CPU.")
        device = "cpu"

    result = analyze_car_image(
        image_path=image_path,
        model_name=args.model_name,
        device=device,
        use_ocr_gpu=args.ocr_gpu,
    )

    data = asdict(result)
    print(json.dumps(data, indent=2, ensure_ascii=False))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()


