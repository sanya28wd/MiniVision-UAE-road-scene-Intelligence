from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _normalize_caption(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return "Road signboard scene."
    if not text.endswith("."):
        text += "."
    return text


def _iter_images(root: Path, max_images: int | None) -> list[Path]:
    images = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]
    if max_images is not None:
        images = images[:max_images]
    return images


def _infer_split(image_path: Path, dataset_root: Path) -> str:
    try:
        rel = image_path.relative_to(dataset_root)
    except ValueError:
        return "unknown"
    if len(rel.parts) <= 1:
        return "unspecified"
    return rel.parts[0]


@dataclass
class CaptionResult:
    caption: str
    ocr_text: str


class TemplateCaptionGenerator:
    """Fast fallback captioner that does not require model downloads."""

    source = "template"

    def __init__(self, use_ocr: bool = False, ocr_mode: str = "concise"):
        self.ocr = None
        self.ocr_mode = ocr_mode
        if use_ocr:
            try:
                from training.ocr_injection import OCRInjector

                self.ocr = OCRInjector(use_gpu=False)
            except Exception:
                self.ocr = None

    def generate(self, image: Image.Image) -> CaptionResult:
        ocr_text = ""
        if self.ocr is not None:
            raw = self.ocr.extract_ocr(image)
            ocr_text = self.ocr.clean_ocr_text(raw, mode=self.ocr_mode)

        if ocr_text:
            cap = f"Traffic signboard image with visible text: {ocr_text}"
        else:
            cap = "Traffic scene with road signboards"
        return CaptionResult(caption=_normalize_caption(cap), ocr_text=ocr_text)


class BLIPCaptionGenerator:
    source = "blip"

    def __init__(
        self,
        model_name: str,
        device: str,
        prompt: str | None,
        max_new_tokens: int,
        use_ocr: bool,
        ocr_mode: str,
    ):
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.torch = torch
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(device)
        self.model.eval()
        self.device = device
        self.prompt = prompt.strip() if prompt else ""
        self.max_new_tokens = max_new_tokens

        self.ocr = None
        self.ocr_mode = ocr_mode
        if use_ocr:
            try:
                from training.ocr_injection import OCRInjector

                self.ocr = OCRInjector(use_gpu=False)
            except Exception:
                self.ocr = None

    def _blip_generate(self, image: Image.Image) -> str:
        if self.prompt:
            inputs = self.processor(images=image, text=self.prompt, return_tensors="pt")
        else:
            inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return self.processor.decode(output_ids[0], skip_special_tokens=True).strip()

    def generate(self, image: Image.Image) -> CaptionResult:
        caption = _normalize_caption(self._blip_generate(image))
        ocr_text = ""
        if self.ocr is not None:
            raw = self.ocr.extract_ocr(image)
            ocr_text = self.ocr.clean_ocr_text(raw, mode=self.ocr_mode)

        if ocr_text:
            caption = _normalize_caption(f"{caption.rstrip('.')} Visible sign text: {ocr_text}")

        return CaptionResult(caption=caption, ocr_text=ocr_text)


def _read_existing_ids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    seen: set[str] = set()
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            image_id = row.get("image_id")
            if isinstance(image_id, str) and image_id:
                seen.add(image_id)
    return seen


def _build_row(
    image_path: Path,
    image_id: str,
    split: str,
    dataset_tag: str,
    result: CaptionResult,
    source: str,
) -> dict:
    return {
        "image_id": image_id,
        "caption": result.caption,
        "language": "en",
        "scene_type": "street",
        "location_tag": "uae_unknown",
        "contains_text": bool(result.ocr_text),
        "split": split,
        "dataset": dataset_tag,
        "source": f"autogen_{source}_signboard",
        "image_name": image_path.name,
    }


def _device_auto(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate captions for signboard datasets (safety/train) into JSONL for training."
    )
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument(
        "--dataset-dirs",
        nargs="+",
        default=["data/safety dataset", "data/train"],
        help="One or more image roots (relative to --project-root unless absolute).",
    )
    parser.add_argument(
        "--images-base",
        type=str,
        default="data",
        help="Base path used to build image_id relative paths for training loaders.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/annotations/signboard_captions_train.jsonl",
    )
    parser.add_argument(
        "--generator",
        choices=["blip", "template"],
        default="blip",
        help="blip: better captions; template: very fast smoke-test mode.",
    )
    parser.add_argument("--model-name", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--device", type=str, default="auto", help="auto|cpu|mps|cuda")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=28)
    parser.add_argument("--max-images-per-dataset", type=int, default=0, help="0 = all")
    parser.add_argument("--resume", action="store_true", help="Skip image_ids already in output JSONL")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite output file from scratch")
    parser.add_argument("--dry-run", action="store_true", help="Print rows only, do not write file")
    parser.add_argument("--ocr", action="store_true", help="Append cleaned OCR text into captions when available")
    parser.add_argument("--ocr-mode", choices=["concise", "exact"], default="concise")
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args()


def _resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (project_root / path).resolve()


def _build_generator(args: argparse.Namespace):
    if args.generator == "template":
        return TemplateCaptionGenerator(use_ocr=args.ocr, ocr_mode=args.ocr_mode), "cpu"

    device = _device_auto(args.device)
    gen = BLIPCaptionGenerator(
        model_name=args.model_name,
        device=device,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        use_ocr=args.ocr,
        ocr_mode=args.ocr_mode,
    )
    return gen, device


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    output_path = _resolve_path(project_root, args.output)
    images_base = _resolve_path(project_root, args.images_base)

    max_per_dataset = None if args.max_images_per_dataset <= 0 else args.max_images_per_dataset

    generator, resolved_device = _build_generator(args)
    print(f"Caption generator: {args.generator} | device: {resolved_device}")

    dataset_roots: list[Path] = [_resolve_path(project_root, p) for p in args.dataset_dirs]
    for root in dataset_roots:
        if not root.exists():
            raise FileNotFoundError(f"Dataset directory not found: {root}")

    if args.overwrite and output_path.exists() and not args.dry_run:
        output_path.unlink()

    seen_ids: set[str] = set()
    if args.resume and not args.dry_run:
        seen_ids = _read_existing_ids(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_seen = 0
    total_written = 0
    open_mode = "a" if (args.resume and output_path.exists() and not args.overwrite) else "w"

    out_file = None if args.dry_run else output_path.open(open_mode, encoding="utf-8")
    try:
        for ds_root in dataset_roots:
            image_paths = _iter_images(ds_root, max_per_dataset)
            print(f"Dataset: {ds_root} | images: {len(image_paths)}")

            for image_path in image_paths:
                total_seen += 1
                try:
                    image_id = str(image_path.relative_to(images_base))
                except ValueError:
                    image_id = str(image_path.relative_to(project_root))

                if image_id in seen_ids:
                    continue

                with Image.open(image_path).convert("RGB") as image:
                    result = generator.generate(image)

                row = _build_row(
                    image_path=image_path,
                    image_id=image_id,
                    split=_infer_split(image_path, ds_root),
                    dataset_tag=ds_root.name,
                    result=result,
                    source=generator.source,
                )

                if args.dry_run:
                    print(json.dumps(row, ensure_ascii=False))
                else:
                    out_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    total_written += 1

                if total_seen % max(args.log_every, 1) == 0:
                    print(f"Processed {total_seen} images | written {total_written}")

    finally:
        if out_file is not None:
            out_file.close()

    mode = "dry-run" if args.dry_run else "write"
    print(f"Done ({mode}). seen={total_seen}, written={total_written}")
    if not args.dry_run:
        print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
