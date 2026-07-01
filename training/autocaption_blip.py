    prompt = args.prompt.strip() or None
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor



def collect_images(images_dir: Path, max_images: int | None = None) -> list[Path]:
    image_paths = [
        p for p in sorted(images_dir.rglob("*")) if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]
    if max_images is not None:
        image_paths = image_paths[:max_images]
    return image_paths


def collect_manifest_images(manifest_path: Path, project_root: Path, max_images: int | None) -> list[Path]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    paths: list[Path] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
    return seen


def generate_caption(
    image: Image.Image,
    processor: BlipProcessor,
    model: torch.nn.Module,
    device: str,
    prompt: str | None,
    max_new_tokens: int,
) -> str:
    if prompt:
        inputs = processor(images=image, text=prompt, return_tensors="pt")
    else:
        inputs = processor(images=image, return_tensors="pt")

    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return processor.decode(output_ids[0], skip_special_tokens=True).strip()


def make_row(image_id: str, caption: str, model_name: str, contains_text: bool, location_tag: str) -> dict[str, Any]:
    return {
        "image_id": image_id,
        "caption": caption,
        "language": "en",
        "scene_type": "unknown",
        "location_tag": location_tag,
        "contains_text": contains_text,
        "source": f"autogen_blip:{model_name}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-generate draft captions for UAE images using BLIP.")
    parser.add_argument("--images-dir", type=str, default="data/uae_images")
    parser.add_argument("--manifest", type=str, default="", help="Optional manifest JSONL referencing crop_path/image_path")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--output", type=str, default="data/annotations/captions_blip_draft.jsonl")
    parser.add_argument("--model-name", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
    )
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument(
        "--prompt-mode",
        type=str,
        choices=["auto", "plates", "direction"],
        default="auto",
        help="Use built-in prompts for plate or directional descriptions (ignored if --prompt is set).",
    )
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images")
    parser.add_argument("--resume", action="store_true", help="Skip images that already exist in output JSONL")
    parser.add_argument("--dry-run", action="store_true", help="Generate and print captions without writing output file")
    parser.add_argument("--ocr", action="store_true", help="Use EasyOCR (if available) to append visible text cues")
    parser.add_argument("--ocr-max-chars", type=int, default=80, help="Trim OCR snippet to this many chars")
def make_row(image_id: str, caption: str, model_name: str) -> dict[str, Any]:
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    max_images = None if args.max_images <= 0 else args.max_images
        "location_tag": "uae_unknown",
        "contains_text": False,

    if args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.is_absolute():
            manifest_path = (project_root / manifest_path).resolve()
    else:
        images_dir = Path(args.images_dir)
        image_paths = collect_images(images_dir, max_images=max_images)
        if not image_paths:
            raise SystemExit(f"No images found in: {images_dir}")
        images_base = images_dir

    existing_ids: set[str] = set()
    if args.resume and not args.dry_run:
        existing_ids = read_existing_image_ids(output_path)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
    parser.add_argument("--prompt", type=str, default="")
    processor = BlipProcessor.from_pretrained(args.model_name)
    model = BlipForConditionalGeneration.from_pretrained(args.model_name).to(device)
            ocr_reader = easyocr.Reader(["en", "ar"], gpu=False)
        except Exception as exc:  # pragma: no cover
            print(f"[WARN] Failed to initialize EasyOCR: {exc}")

    total = 0
    written = 0

    out_file = None
    if not args.dry_run:
        out_file = output_path.open("a", encoding="utf-8")

    try:
        for path in image_paths:
            rel_image_id = str(path.relative_to(images_dir))
            try:
                rel_image_id = str(path.relative_to(images_base))
            except ValueError:
                rel_image_id = path.name
            if rel_image_id in existing_ids:
                continue

                max_new_tokens=args.max_new_tokens,
            )
            row = make_row(image_id=rel_image_id, caption=caption, model_name=args.model_name)
            caption = caption.strip()
            if not caption:
                caption = "road sign crop"
            caption = f"Road sign detail: {caption.rstrip('. ')}."
            ocr_tokens: list[str] = []
            if ocr_reader is not None:
                raw = ocr_reader.readtext(np.array(image.convert("RGB")), detail=0)
                ocr_tokens = [str(x).strip() for x in raw if str(x).strip()]
    image_paths = collect_images(images_dir, max_images=max_images)
    if not image_paths:
        raise SystemExit(f"No images found in: {images_dir}")
                written += 1

            if total % 20 == 0:
                print(f"Processed {total} images...")
    finally:
        if out_file is not None:
            out_file.close()

    mode = "dry run" if args.dry_run else "write"
    print(f"Done ({mode}). Generated captions: {total}; written: {written}")
    if not args.dry_run:
        print(f"Output: {output_path}")


if __name__ == "__main__":
    main()


