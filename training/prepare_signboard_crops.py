from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from datasets import build_dotas_signboard_dataset

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def ensure_relative(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def iter_user_images(images_dir: Path, max_images: int | None) -> list[Path]:
    paths = [p for p in sorted(images_dir.rglob("*")) if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    if max_images is not None:
        paths = paths[:max_images]
    return paths


def clamp_bbox(bbox: list[float], width: int, height: int, padding: int) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    x0 = max(int(x) - padding, 0)
    y0 = max(int(y) - padding, 0)
    x1 = min(int(x + w) + padding, width)
    y1 = min(int(y + h) + padding, height)
    return x0, y0, x1, y1


def draw_overlay(image: Image.Image, annotations: list[dict[str, Any]]) -> Image.Image:
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    palette = [
        "#d7263d",
        "#1b998b",
        "#f46036",
        "#2e294e",
        "#3a86ff",
        "#8338ec",
        "#ffbe0b",
    ]
    for idx, ann in enumerate(annotations):
        bbox = clamp_bbox(ann["bbox"], image.width, image.height, padding=0)
        color = palette[idx % len(palette)]
        draw.rectangle(bbox, outline=color, width=3)
        label = ann.get("category_name", "unknown")
        draw.text((bbox[0] + 4, bbox[1] + 4), label, fill=color)
    return overlay


def process_dotas(
    project_root: Path,
    split: str,
    max_images: int | None,
    output_dir: Path,
    crop_padding: int,
    save_overlays: bool,
) -> list[dict[str, Any]]:
    dataset = build_dotas_signboard_dataset(project_root, split=split)
    manifest: list[dict[str, Any]] = []

    crop_dir = output_dir / "crops" / "dotas"
    crop_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = output_dir / "overlays" / "dotas"
    if save_overlays:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for sample in dataset:
        if max_images is not None and total >= max_images:
            break
        total += 1

        image = sample["image"]
        annotations = sample["annotations"]
        image_name = Path(sample["image_id"]).name
        image_path = dataset.images_dir / image_name

        if save_overlays and annotations:
            overlay = draw_overlay(image, annotations)
            overlay.save(overlay_dir / image_name)

        for idx, ann in enumerate(annotations):
            if not ann.get("bbox"):
                continue
            bbox = clamp_bbox(ann["bbox"], image.width, image.height, padding=crop_padding)
            if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                continue

            crop = image.crop(bbox)
            crop_name = f"{image_path.stem}_bbox{idx:03d}.jpg"
            crop_path = crop_dir / crop_name
            crop.save(crop_path)

            manifest.append(
                {
                    "dataset": "dotas",
                    "source": "DoTaS.coco",
                    "image_path": ensure_relative(image_path, project_root),
                    "crop_path": ensure_relative(crop_path, project_root),
                    "category_name": ann.get("category_name", "unknown"),
                    "bbox": [float(v) for v in ann.get("bbox", [])],
                }
            )

    print(f"DoTaS processed: {total} images | crops written: {len(manifest)}")
    return manifest


def process_uae_images(project_root: Path, images_dir: Path, max_images: int | None, output_dir: Path) -> list[dict[str, Any]]:
    crop_dir = output_dir / "crops" / "uae"
    crop_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    image_paths = iter_user_images(images_dir, max_images=max_images)
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        crop_path = crop_dir / path.name
        image.save(crop_path)
        manifest.append(
            {
                "dataset": "uae",
                "source": "uae_images",
                "image_path": ensure_relative(path, project_root),
                "crop_path": ensure_relative(crop_path, project_root),
                "category_name": "full_image",
                "bbox": [0, 0, image.width, image.height],
            }
        )
    print(f"UAE images duplicated: {len(manifest)}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge DoTaS COCO detections with local UAE images and export crops.")
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--dotas-split", type=str, default="train")
    parser.add_argument("--max-dotas", type=int, default=0, help="0 means all")
    parser.add_argument("--max-uae", type=int, default=0, help="0 means all")
    parser.add_argument("--uae-dir", type=str, default="data/uae_images")
    parser.add_argument("--output-dir", type=str, default="data/merged_signboards")
    parser.add_argument("--crop-padding", type=int, default=6)
    parser.add_argument("--overlays", action="store_true")
    parser.add_argument("--manifest", type=str, default="data/merged_signboards/manifest.jsonl")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    max_dotas = None if args.max_dotas <= 0 else args.max_dotas
    max_uae = None if args.max_uae <= 0 else args.max_uae

    manifest: list[dict[str, Any]] = []
    manifest.extend(
        process_dotas(
            project_root=project_root,
            split=args.dotas_split,
            max_images=max_dotas,
            output_dir=output_dir,
            crop_padding=args.crop_padding,
            save_overlays=args.overlays,
        )
    )

    images_dir = project_root / args.uae_dir
    if images_dir.exists():
        manifest.extend(process_uae_images(project_root, images_dir, max_uae, output_dir))
    else:
        print(f"[WARN] UAE images directory not found: {images_dir}")

    manifest_path = project_root / args.manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Manifest written: {manifest_path} ({len(manifest)} rows)")


if __name__ == "__main__":
    main()

