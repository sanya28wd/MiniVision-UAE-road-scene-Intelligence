from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset


class BaseJSONLDataset(Dataset):
    """Base dataset for JSONL annotations with image references."""

    def __init__(self, annotations_path: str | Path, images_dir: str | Path, strict_images: bool = True):
        self.annotations_path = Path(annotations_path)
        self.images_dir = Path(images_dir)
        self.strict_images = strict_images
        self.samples = self._load_jsonl(self.annotations_path)

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{idx}: {exc}") from exc
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_image_path(self, image_id: str) -> Path:
        path = self.images_dir / image_id
        if self.strict_images and not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        return path


class CaptionDataset(BaseJSONLDataset):
    """Image-caption dataset.

    Returns dict with:
      image (PIL), caption (str), image_id (str), metadata (dict)
    """

    required_keys = {"image_id", "caption"}

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.samples[index]
        missing = self.required_keys - row.keys()
        if missing:
            raise KeyError(f"Missing keys in caption row {index}: {sorted(missing)}")

        image_path = self._resolve_image_path(row["image_id"])
        image = Image.open(image_path).convert("RGB")

        metadata = {k: v for k, v in row.items() if k not in self.required_keys}
        return {
            "image": image,
            "caption": row["caption"],
            "image_id": row["image_id"],
            "metadata": metadata,
        }


class VQADataset(BaseJSONLDataset):
    """Image-question-answer dataset.

    Returns dict with:
      image (PIL), question (str), answer (str), image_id (str), metadata (dict)
    """

    required_keys = {"image_id", "question", "answer"}

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.samples[index]
        missing = self.required_keys - row.keys()
        if missing:
            raise KeyError(f"Missing keys in VQA row {index}: {sorted(missing)}")

        image_path = self._resolve_image_path(row["image_id"])
        image = Image.open(image_path).convert("RGB")

        metadata = {k: v for k, v in row.items() if k not in self.required_keys}
        return {
            "image": image,
            "question": row["question"],
            "answer": row["answer"],
            "image_id": row["image_id"],
            "metadata": metadata,
        }


class ExplanationDataset(BaseJSONLDataset):
    """Image-question-answer-rationale dataset.

    Returns dict with:
      image (PIL), question (str), answer (str), rationale (str), image_id (str), metadata (dict)
    """

    required_keys = {"image_id", "question", "answer", "rationale"}

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.samples[index]
        missing = self.required_keys - row.keys()
        if missing:
            raise KeyError(f"Missing keys in explanation row {index}: {sorted(missing)}")

        image_path = self._resolve_image_path(row["image_id"])
        image = Image.open(image_path).convert("RGB")

        metadata = {k: v for k, v in row.items() if k not in self.required_keys}
        return {
            "image": image,
            "question": row["question"],
            "answer": row["answer"],
            "rationale": row["rationale"],
            "image_id": row["image_id"],
            "metadata": metadata,
        }


class CocoDetectionDataset(Dataset):
    """COCO-style detection dataset for signboard/scene understanding."""

    def __init__(self, annotations_path: str | Path, images_dir: str | Path, min_area: float = 0.0):
        self.annotations_path = Path(annotations_path)
        self.images_dir = Path(images_dir)
        self.min_area = float(min_area)

        data = self._load_coco(self.annotations_path)
        self.images = {img["id"]: img for img in data.get("images", [])}
        self.image_ids = sorted(self.images.keys())
        self.categories = {cat["id"]: cat for cat in data.get("categories", [])}
        self._annotations_by_image = self._group_annotations(data.get("annotations", []))

    @staticmethod
    def _load_coco(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _group_annotations(annotations: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
        grouped: dict[int, list[dict[str, Any]]] = {}
        for ann in annotations:
            grouped.setdefault(int(ann["image_id"]), []).append(ann)
        return grouped

    @staticmethod
    def _bbox_area(bbox: list[Any]) -> float:
        x, y, w, h = (float(v) for v in bbox)
        return w * h

    def _format_annotation(self, ann: dict[str, Any]) -> dict[str, Any]:
        bbox = [float(v) for v in ann.get("bbox", [0, 0, 0, 0])]
        category = self.categories.get(ann.get("category_id"), {})
        area = float(ann.get("area", self._bbox_area(bbox)))
        if area < self.min_area:
            return {}
        return {
            "bbox": bbox,
            "category_id": int(ann.get("category_id", -1)),
            "category_name": category.get("name", "unknown"),
            "area": area,
            "iscrowd": int(ann.get("iscrowd", 0)),
        }

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_id = self.image_ids[index]
        image_info = self.images[image_id]
        image_path = self.images_dir / image_info["file_name"]
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")
        raw_annotations = self._annotations_by_image.get(image_id, [])
        annotations = [a for a in (self._format_annotation(ann) for ann in raw_annotations) if a]

        if annotations:
            boxes = torch.tensor([ann["bbox"] for ann in annotations], dtype=torch.float32)
            labels = torch.tensor([ann["category_id"] for ann in annotations], dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        return {
            "image": image,
            "boxes": boxes,
            "labels": labels,
            "image_id": image_info["file_name"],
            "coco_image": image_info,
            "annotations": annotations,
        }


def build_week5_datasets(project_root: str | Path) -> dict[str, BaseJSONLDataset]:
    root = Path(project_root)
    images_dir = root / "data" / "uae_images"
    ann_dir = root / "data" / "annotations"
    return {
        "captions": CaptionDataset(ann_dir / "captions.jsonl", images_dir=images_dir),
        "vqa": VQADataset(ann_dir / "vqa.jsonl", images_dir=images_dir),
        "explanations": ExplanationDataset(ann_dir / "explanations.jsonl", images_dir=images_dir),
    }


def build_dotas_signboard_dataset(project_root: str | Path, split: str = "train", min_area: float = 0.0) -> CocoDetectionDataset:
    root = Path(project_root)
    base = root / "data" / "DoTaS.coco" / split
    annotations = base / "_annotations.coco.json"
    if not annotations.exists():
        raise FileNotFoundError(f"Missing COCO annotations: {annotations}")
    return CocoDetectionDataset(annotations, images_dir=base, min_area=min_area)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    datasets = build_week5_datasets(root)
    for name, ds in datasets.items():
        first = ds[0]
        keys = ", ".join(sorted(first.keys()))
        print(f"{name}: {len(ds)} samples | first keys: {keys} | image_id: {first['image_id']}")

    try:
        dotas = build_dotas_signboard_dataset(root)
    except FileNotFoundError as exc:
        print(f"dotas_signboards: {exc}")
    else:
        sample = dotas[0]
        print(
            "dotas_signboards: "
            f"{len(dotas)} images | categories={len(dotas.categories)} | "
            f"first image={sample['image_id']} | boxes={len(sample['annotations'])}"
        )
