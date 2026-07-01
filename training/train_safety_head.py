"""
Training script for the SafetyHead accident-risk classifier.

This version trains from the real JSONL split files instead of inferring labels
from filenames. It also adds:
  - class-weighted loss
  - weighted sampling for imbalanced data
  - validation/test evaluation with confusion matrix + macro F1
  - optional use of safety captions as text prompts during training

Example:
  python training/train_safety_head.py \
    --project-root . \
    --train-jsonl data/splits/safety_train.jsonl \
    --val-jsonl data/splits/safety_val.jsonl \
    --test-jsonl data/splits/safety_test.jsonl \
    --epochs 25 \
    --batch-size 8 \
    --lr 1e-4 \
    --checkpoint models/checkpoints/minivision_safety_v2.pt \
    --report evaluation/safety_training_v2_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from minivision_core.api import load_minivision
from minivision_core.safety_predictor import SafetyHead


LABEL_TO_INDEX = {
    "SAFE": 0,
    "MEDIUM": 1,
    "HIGH": 2,
    "CRITICAL": 3,
}
INDEX_TO_LABEL = {value: key for key, value in LABEL_TO_INDEX.items()}


def load_jsonl(path: str) -> List[Dict]:
    records: List[Dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_caption_lookup(paths: Sequence[str]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        for record in load_jsonl(path):
            image_id = record.get("image_id")
            caption = record.get("caption")
            if image_id and caption and image_id not in lookup:
                lookup[image_id] = str(caption).strip()
    return lookup


class SafetyJSONLDataset(Dataset):
    """Safety dataset backed by the JSONL split files."""

    def __init__(
        self,
        records: Sequence[Dict],
        project_root: Path,
        caption_lookup: Optional[Dict[str, str]] = None,
        use_caption_text: bool = True,
    ):
        self.project_root = project_root
        self.caption_lookup = caption_lookup or {}
        self.use_caption_text = use_caption_text
        self.samples: List[Dict] = []

        for record in records:
            label_name = str(record.get("safety_label", "")).upper()
            if label_name not in LABEL_TO_INDEX:
                continue

            image_path = record.get("image_path")
            if not image_path:
                continue

            resolved_path = Path(image_path)
            if not resolved_path.is_absolute():
                resolved_path = project_root / resolved_path

            self.samples.append(
                {
                    "image_id": record.get("image_id", resolved_path.name),
                    "image_path": resolved_path,
                    "label_name": label_name,
                    "label_index": LABEL_TO_INDEX[label_name],
                    "caption": self.caption_lookup.get(record.get("image_id", ""), ""),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Image.Image, int, str, str]:
        sample = self.samples[idx]
        image = Image.open(sample["image_path"]).convert("RGB")
        text_prompt = "assess traffic safety"
        if self.use_caption_text and sample["caption"]:
            text_prompt = f"assess traffic safety: {sample['caption']}"
        return image, sample["label_index"], text_prompt, sample["image_id"]


def collate_safety_batch(batch: Sequence[Tuple[Image.Image, int, str, str]]):
    images, labels, prompts, image_ids = zip(*batch)
    return list(images), torch.tensor(labels, dtype=torch.long), list(prompts), list(image_ids)


def compute_fused_batch(
    model,
    images: Sequence[Image.Image],
    prompts: Sequence[str],
) -> torch.Tensor:
    fused_list: List[torch.Tensor] = []
    with torch.no_grad():
        for image, prompt in zip(images, prompts):
            visual_tokens, _ = model.vision.encode_image(image)
            text_tokens, _ = model.text.encode_text_tokens(
                prompt,
                max_length=model.config.max_text_len,
            )
            fused_list.append(model.fusion(visual_tokens, text_tokens))
    return torch.cat(fused_list, dim=0)


def build_class_weights(labels: Sequence[int], device: str) -> torch.Tensor:
    counts = Counter(labels)
    total = float(sum(counts.values()))
    weights = []
    for class_idx in range(len(LABEL_TO_INDEX)):
        count = max(1, counts.get(class_idx, 0))
        weights.append(total / count)
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return weight_tensor / weight_tensor.mean()


def build_weighted_sampler(labels: Sequence[int]) -> WeightedRandomSampler:
    counts = Counter(labels)
    sample_weights = [1.0 / max(1, counts[label]) for label in labels]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def confusion_matrix(predictions: Sequence[int], labels: Sequence[int], num_classes: int) -> List[List[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for truth, pred in zip(labels, predictions):
        matrix[truth][pred] += 1
    return matrix


def per_class_metrics(matrix: Sequence[Sequence[int]]) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    num_classes = len(matrix)
    for idx in range(num_classes):
        tp = matrix[idx][idx]
        fp = sum(matrix[row][idx] for row in range(num_classes) if row != idx)
        fn = sum(matrix[idx][col] for col in range(num_classes) if col != idx)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
        metrics[INDEX_TO_LABEL[idx]] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(matrix[idx]),
        }
    return metrics


def macro_f1(metrics: Dict[str, Dict[str, float]]) -> float:
    if not metrics:
        return 0.0
    return sum(item["f1"] for item in metrics.values()) / len(metrics)


def evaluate(
    model,
    safety_head: SafetyHead,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: str,
) -> Dict[str, object]:
    safety_head.eval()
    losses: List[float] = []
    all_predictions: List[int] = []
    all_labels: List[int] = []

    for images, labels, prompts, _image_ids in dataloader:
        labels = labels.to(device)
        fused = compute_fused_batch(model, images, prompts)
        logits, _ = safety_head(fused)
        loss = loss_fn(logits, labels)
        losses.append(float(loss.item()))

        predictions = torch.argmax(logits, dim=-1)
        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    matrix = confusion_matrix(all_predictions, all_labels, len(LABEL_TO_INDEX))
    class_metrics = per_class_metrics(matrix)
    accuracy = (
        sum(int(pred == truth) for pred, truth in zip(all_predictions, all_labels)) / len(all_labels)
        if all_labels
        else 0.0
    )

    return {
        "loss": sum(losses) / len(losses) if losses else 0.0,
        "accuracy": accuracy,
        "macro_f1": macro_f1(class_metrics),
        "class_metrics": class_metrics,
        "confusion_matrix": matrix,
    }


def summarize_split(name: str, dataset: SafetyJSONLDataset) -> None:
    counts = Counter(sample["label_name"] for sample in dataset.samples)
    print(f"\n{name} split: {len(dataset)} images")
    for label_name in LABEL_TO_INDEX:
        print(f"  - {label_name:<8} {counts.get(label_name, 0)}")


def train_safety_head(args: argparse.Namespace) -> None:
    print("\n" + "=" * 80)
    print("SAFETY HEAD TRAINING")
    print("=" * 80)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    print("\nLoading MiniVision backbone...")
    model = load_minivision(device=device)
    print("MiniVision loaded")

    caption_lookup = load_caption_lookup(
        [
            args.caption_jsonl,
            str(PROJECT_ROOT / "data/annotations/safety_captions_descriptive.jsonl"),
            str(PROJECT_ROOT / "data/annotations/safety_captions_blip.jsonl"),
        ]
    )

    train_dataset = SafetyJSONLDataset(
        load_jsonl(args.train_jsonl),
        project_root=Path(args.project_root).resolve(),
        caption_lookup=caption_lookup,
        use_caption_text=not args.disable_caption_text,
    )
    val_dataset = SafetyJSONLDataset(
        load_jsonl(args.val_jsonl),
        project_root=Path(args.project_root).resolve(),
        caption_lookup=caption_lookup,
        use_caption_text=not args.disable_caption_text,
    )
    test_dataset = SafetyJSONLDataset(
        load_jsonl(args.test_jsonl),
        project_root=Path(args.project_root).resolve(),
        caption_lookup=caption_lookup,
        use_caption_text=not args.disable_caption_text,
    )

    if not train_dataset or not val_dataset or not test_dataset:
        raise RuntimeError("One or more safety splits are empty. Check your JSONL paths.")

    summarize_split("Train", train_dataset)
    summarize_split("Val", val_dataset)
    summarize_split("Test", test_dataset)

    train_labels = [sample["label_index"] for sample in train_dataset.samples]
    class_weights = build_class_weights(train_labels, device=device)
    print(f"\nClass weights: {[round(float(x), 3) for x in class_weights.cpu().tolist()]}")

    sampler = build_weighted_sampler(train_labels) if not args.disable_weighted_sampler else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=0,
        collate_fn=collate_safety_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_safety_batch,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_safety_batch,
    )

    safety_head = SafetyHead(hidden_dim=model.config.fusion_hidden_dim, num_risk_classes=4).to(device)
    optimizer = torch.optim.AdamW(
        safety_head.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
    }

    best_val_macro_f1 = -1.0
    best_checkpoint_payload: Optional[Dict] = None

    print("\nStarting training...")
    for epoch in range(args.epochs):
        safety_head.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False)
        for images, labels, prompts, _image_ids in progress:
            labels = labels.to(device)
            fused = compute_fused_batch(model, images, prompts)
            logits, _ = safety_head(fused)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            predictions = torch.argmax(logits, dim=-1)
            running_loss += float(loss.item())
            running_total += labels.size(0)
            running_correct += int((predictions == labels).sum().item())

            avg_loss = running_loss / max(1, progress.n + 1)
            avg_acc = running_correct / max(1, running_total)
            progress.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.3f}")

        train_loss = running_loss / max(1, len(train_loader))
        train_acc = running_correct / max(1, running_total)
        val_metrics = evaluate(model, safety_head, val_loader, loss_fn, device)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(float(val_metrics["loss"]))
        history["val_accuracy"].append(float(val_metrics["accuracy"]))
        history["val_macro_f1"].append(float(val_metrics["macro_f1"]))

        print(
            f"[Epoch {epoch + 1:02d}] "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.3f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.3f} "
            f"val_macro_f1={val_metrics['macro_f1']:.3f}"
        )

        if float(val_metrics["macro_f1"]) > best_val_macro_f1:
            best_val_macro_f1 = float(val_metrics["macro_f1"])
            best_checkpoint_payload = {
                "state_dict": safety_head.state_dict(),
                "label_to_index": LABEL_TO_INDEX,
                "index_to_label": INDEX_TO_LABEL,
                "val_metrics": val_metrics,
                "train_config": {
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "caption_text_enabled": not args.disable_caption_text,
                    "weighted_sampler": not args.disable_weighted_sampler,
                },
            }
            os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
            torch.save(best_checkpoint_payload, args.checkpoint)
            print(f"  Saved best checkpoint to {args.checkpoint}")

    if best_checkpoint_payload is None:
        raise RuntimeError("Training finished without producing a checkpoint.")

    print("\nEvaluating best checkpoint on test split...")
    safety_head.load_state_dict(best_checkpoint_payload["state_dict"])
    test_metrics = evaluate(model, safety_head, test_loader, loss_fn, device)

    report = {
        "model": "SafetyHead",
        "task": "Accident Risk Classification",
        "device": device,
        "train_jsonl": args.train_jsonl,
        "val_jsonl": args.val_jsonl,
        "test_jsonl": args.test_jsonl,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "class_weights": [float(x) for x in class_weights.cpu().tolist()],
        "best_val_macro_f1": best_val_macro_f1,
        "history": history,
        "best_val_metrics": best_checkpoint_payload["val_metrics"],
        "test_metrics": test_metrics,
        "checkpoint": args.checkpoint,
    }

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("\n" + "-" * 80)
    print("TRAINING COMPLETE")
    print("-" * 80)
    print(f"Best val macro F1: {best_val_macro_f1:.3f}")
    print(f"Test accuracy: {float(test_metrics['accuracy']):.3f}")
    print(f"Test macro F1: {float(test_metrics['macro_f1']):.3f}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Report: {args.report}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SafetyHead from JSONL safety splits.")
    parser.add_argument("--project-root", type=str, default=".", help="Project root directory")
    parser.add_argument(
        "--train-jsonl",
        type=str,
        default="data/splits/safety_train.jsonl",
        help="Training split JSONL",
    )
    parser.add_argument(
        "--val-jsonl",
        type=str,
        default="data/splits/safety_val.jsonl",
        help="Validation split JSONL",
    )
    parser.add_argument(
        "--test-jsonl",
        type=str,
        default="data/splits/safety_test.jsonl",
        help="Test split JSONL",
    )
    parser.add_argument(
        "--caption-jsonl",
        type=str,
        default="data/annotations/safety_captions_descriptive.jsonl",
        help="Optional caption JSONL used to enrich text prompts",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument(
        "--disable-caption-text",
        action="store_true",
        help="Use only a generic safety prompt instead of safety captions",
    )
    parser.add_argument(
        "--disable-weighted-sampler",
        action="store_true",
        help="Disable weighted random sampling for class balancing",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to use",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/checkpoints/minivision_safety_v2.pt",
        help="Path to save checkpoint",
    )
    parser.add_argument(
        "--report",
        type=str,
        default="evaluation/safety_training_v2_report.json",
        help="Path to save report JSON",
    )
    return parser.parse_args()


def make_absolute(project_root: Path, path: str) -> str:
    return path if path.startswith("/") else str(project_root / path)


if __name__ == "__main__":
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    os.chdir(project_root)

    args.train_jsonl = make_absolute(project_root, args.train_jsonl)
    args.val_jsonl = make_absolute(project_root, args.val_jsonl)
    args.test_jsonl = make_absolute(project_root, args.test_jsonl)
    args.caption_jsonl = make_absolute(project_root, args.caption_jsonl)
    args.checkpoint = make_absolute(project_root, args.checkpoint)
    args.report = make_absolute(project_root, args.report)

    train_safety_head(args)
