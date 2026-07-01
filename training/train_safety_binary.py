"""
Binary safety training for demo use.

Labels:
  SAFE  = SAFE + MEDIUM
  RISKY = HIGH + CRITICAL

This is the fastest path to a strong demo when the 4-class head is too unstable.
It trains from the real JSONL splits and saves a checkpoint compatible with the
MiniVision app.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from minivision_core.api import load_minivision
from minivision_core.safety_predictor import SafetyHead


BINARY_LABEL_TO_INDEX = {
    "SAFE": 0,
    "RISKY": 1,
}
BINARY_INDEX_TO_LABEL = {value: key for key, value in BINARY_LABEL_TO_INDEX.items()}


def load_jsonl(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_caption_lookup(paths: Sequence[str]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        for row in load_jsonl(path):
            image_id = row.get("image_id")
            caption = row.get("caption")
            if image_id and caption and image_id not in lookup:
                lookup[image_id] = str(caption).strip()
    return lookup


def to_binary_label(label_name: str) -> str:
    label_name = label_name.upper()
    return "SAFE" if label_name in {"SAFE", "MEDIUM"} else "RISKY"


class BinarySafetyDataset(Dataset):
    def __init__(
        self,
        records: Sequence[Dict],
        project_root: Path,
        caption_lookup: Dict[str, str],
        use_caption_text: bool,
    ):
        self.samples: List[Dict] = []
        for row in records:
            label_name = str(row.get("safety_label", "")).upper()
            if label_name not in {"SAFE", "MEDIUM", "HIGH", "CRITICAL"}:
                continue
            image_path = Path(str(row["image_path"]))
            if not image_path.is_absolute():
                image_path = project_root / image_path
            binary_name = to_binary_label(label_name)
            self.samples.append(
                {
                    "image_id": row.get("image_id", image_path.name),
                    "image_path": image_path,
                    "label_name": binary_name,
                    "label_index": BINARY_LABEL_TO_INDEX[binary_name],
                    "caption": caption_lookup.get(row.get("image_id", ""), ""),
                    "original_label": label_name,
                }
            )
        self.use_caption_text = use_caption_text

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Image.Image, int, str]:
        sample = self.samples[idx]
        image = Image.open(sample["image_path"]).convert("RGB")
        prompt = "assess traffic safety risk"
        if self.use_caption_text and sample["caption"]:
            prompt = f"assess traffic safety risk: {sample['caption']}"
        return image, sample["label_index"], prompt


def collate_batch(batch):
    images, labels, prompts = zip(*batch)
    return list(images), torch.tensor(labels, dtype=torch.long), list(prompts)


def compute_fused_batch(model, images, prompts, train_fusion: bool):
    fused = []
    for image, prompt in zip(images, prompts):
        with torch.no_grad():
            visual_tokens, _ = model.vision.encode_image(image)
            text_tokens, _ = model.text.encode_text_tokens(prompt, max_length=model.config.max_text_len)
        if train_fusion:
            fused.append(model.fusion(visual_tokens, text_tokens))
        else:
            with torch.no_grad():
                fused.append(model.fusion(visual_tokens, text_tokens))
    return torch.cat(fused, dim=0)


def build_fused_dataset(model, dataset: BinarySafetyDataset) -> TensorDataset:
    fused_items: List[torch.Tensor] = []
    labels: List[int] = []
    for image, label, prompt in tqdm(dataset, desc="Precomputing fused features", leave=False):
        fused_items.append(compute_fused_batch(model, [image], [prompt], train_fusion=False).detach().cpu())
        labels.append(label)
    if not fused_items:
        raise RuntimeError("Cannot train with an empty fused feature dataset.")
    fused_tensor = torch.cat(fused_items, dim=0)
    label_tensor = torch.tensor(labels, dtype=torch.long)
    return TensorDataset(fused_tensor, label_tensor)


def build_weights(labels: Sequence[int], device: str) -> torch.Tensor:
    counts = Counter(labels)
    total = float(sum(counts.values()))
    weights = [total / max(1, counts.get(class_idx, 0)) for class_idx in range(2)]
    tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return tensor / tensor.mean()


def build_sampler(labels: Sequence[int], risky_boost: float) -> WeightedRandomSampler:
    counts = Counter(labels)
    sample_weights = [
        (1.0 / max(1, counts[label])) * (risky_boost if label == BINARY_LABEL_TO_INDEX["RISKY"] else 1.0)
        for label in labels
    ]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def binary_metrics(predictions: Sequence[int], labels: Sequence[int]) -> Dict[str, object]:
    tp = sum(1 for p, y in zip(predictions, labels) if p == 1 and y == 1)
    tn = sum(1 for p, y in zip(predictions, labels) if p == 0 and y == 0)
    fp = sum(1 for p, y in zip(predictions, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(predictions, labels) if p == 0 and y == 1)

    accuracy = (tp + tn) / len(labels) if labels else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    safe_precision = tn / (tn + fn) if (tn + fn) else 0.0
    safe_recall = tn / (tn + fp) if (tn + fp) else 0.0
    safe_f1 = (
        2 * safe_precision * safe_recall / (safe_precision + safe_recall)
        if (safe_precision + safe_recall)
        else 0.0
    )
    macro_f1 = (f1 + safe_f1) / 2.0

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "safe_recall": safe_recall,
        "risky_recall": recall,
        "risky_precision": precision,
        "risky_f1": f1,
        "class_metrics": {
            "SAFE": {
                "precision": safe_precision,
                "recall": safe_recall,
                "f1": safe_f1,
                "support": sum(1 for y in labels if y == 0),
            },
            "RISKY": {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": sum(1 for y in labels if y == 1),
            },
        },
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def metrics_from_probabilities(
    risky_probabilities: Sequence[float],
    labels: Sequence[int],
    threshold: float,
) -> Dict[str, object]:
    predictions = [1 if probability >= threshold else 0 for probability in risky_probabilities]
    metrics = binary_metrics(predictions, labels)
    metrics["decision_threshold"] = float(threshold)
    return metrics


def select_decision_threshold(
    risky_probabilities: Sequence[float],
    labels: Sequence[int],
    target_risky_recall: float,
    min_safe_recall: float,
) -> Tuple[float, Dict[str, object]]:
    candidates = sorted(set([0.0, 1.0, *[float(value) for value in risky_probabilities]]))
    best_threshold: Optional[float] = None
    best_metrics: Optional[Dict[str, object]] = None
    best_score: Optional[Tuple[float, float, float, float]] = None

    for threshold in candidates:
        metrics = metrics_from_probabilities(risky_probabilities, labels, threshold)
        risky_recall = float(metrics["risky_recall"])
        safe_recall = float(metrics["safe_recall"])
        macro_f1 = float(metrics["macro_f1"])
        risky_precision = float(metrics["risky_precision"])
        meets_recall = risky_recall >= target_risky_recall
        meets_safe_floor = safe_recall >= min_safe_recall
        score = (
            1.0 if meets_recall and meets_safe_floor else 0.0,
            macro_f1,
            risky_precision,
            safe_recall,
        )
        if best_score is None or score > best_score:
            best_threshold = threshold
            best_metrics = metrics
            best_score = score

    if best_threshold is None or best_metrics is None:
        raise RuntimeError("Could not select a decision threshold.")
    return best_threshold, best_metrics


def evaluate(
    model,
    head,
    dataloader,
    loss_fn,
    device: str,
    train_fusion: bool,
    decision_threshold: Optional[float],
) -> Dict[str, object]:
    head.eval()
    losses: List[float] = []
    risky_probabilities: List[float] = []
    labels_all: List[int] = []
    for images, labels, prompts in dataloader:
        labels = labels.to(device)
        fused = compute_fused_batch(model, images, prompts, train_fusion=train_fusion)
        logits, _ = head(fused)
        loss = loss_fn(logits, labels)
        losses.append(float(loss.item()))
        probabilities = torch.softmax(logits, dim=-1)
        risky_probabilities.extend(probabilities[:, BINARY_LABEL_TO_INDEX["RISKY"]].cpu().tolist())
        labels_all.extend(labels.cpu().tolist())
    threshold = 0.5 if decision_threshold is None else decision_threshold
    metrics = metrics_from_probabilities(risky_probabilities, labels_all, threshold)
    metrics["risky_probabilities"] = risky_probabilities
    metrics["loss"] = sum(losses) / len(losses) if losses else 0.0
    return metrics


def evaluate_fused(
    head,
    dataloader,
    loss_fn,
    device: str,
    decision_threshold: Optional[float],
) -> Dict[str, object]:
    head.eval()
    losses: List[float] = []
    risky_probabilities: List[float] = []
    labels_all: List[int] = []
    for fused, labels in dataloader:
        fused = fused.to(device)
        labels = labels.to(device)
        logits, _ = head(fused)
        loss = loss_fn(logits, labels)
        losses.append(float(loss.item()))
        probabilities = torch.softmax(logits, dim=-1)
        risky_probabilities.extend(probabilities[:, BINARY_LABEL_TO_INDEX["RISKY"]].cpu().tolist())
        labels_all.extend(labels.cpu().tolist())
    threshold = 0.5 if decision_threshold is None else decision_threshold
    metrics = metrics_from_probabilities(risky_probabilities, labels_all, threshold)
    metrics["risky_probabilities"] = risky_probabilities
    metrics["loss"] = sum(losses) / len(losses) if losses else 0.0
    return metrics


def summarize(name: str, dataset: BinarySafetyDataset) -> None:
    counts = Counter(sample["label_name"] for sample in dataset.samples)
    print(f"\n{name}: {len(dataset)}")
    print(f"  SAFE : {counts.get('SAFE', 0)}")
    print(f"  RISKY: {counts.get('RISKY', 0)}")


def train(args: argparse.Namespace) -> None:
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    model = load_minivision(device=device, caption_checkpoint=args.caption_checkpoint)

    caption_lookup = load_caption_lookup(
        [
            args.caption_jsonl,
            str(PROJECT_ROOT / "data/annotations/safety_captions_descriptive.jsonl"),
            str(PROJECT_ROOT / "data/annotations/safety_captions_blip.jsonl"),
        ]
    )

    project_root = Path(args.project_root).resolve()
    train_ds = BinarySafetyDataset(load_jsonl(args.train_jsonl), project_root, caption_lookup, not args.disable_caption_text)
    val_ds = BinarySafetyDataset(load_jsonl(args.val_jsonl), project_root, caption_lookup, not args.disable_caption_text)
    test_ds = BinarySafetyDataset(load_jsonl(args.test_jsonl), project_root, caption_lookup, not args.disable_caption_text)

    summarize("Train split", train_ds)
    summarize("Val split", val_ds)
    summarize("Test split", test_ds)

    train_labels = [sample["label_index"] for sample in train_ds.samples]
    class_weights = build_weights(train_labels, device)
    print(f"Class weights: {[round(float(x), 3) for x in class_weights.cpu().tolist()]}")

    sampler = None if args.disable_weighted_sampler else build_sampler(train_labels, args.risky_sampler_boost)
    use_fused_cache = not args.train_fusion and not args.disable_feature_cache
    if use_fused_cache:
        print("Feature cache: enabled")
        train_data = build_fused_dataset(model, train_ds)
        val_data = build_fused_dataset(model, val_ds)
        test_data = build_fused_dataset(model, test_ds)
        train_loader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            num_workers=0,
        )
        val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    else:
        print("Feature cache: disabled")
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            num_workers=0,
            collate_fn=collate_batch,
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch)

    head = SafetyHead(hidden_dim=model.config.fusion_hidden_dim, num_risk_classes=2).to(device)
    params = list(head.parameters())
    if args.train_fusion:
        model.fusion.train()
        params.extend([p for p in model.fusion.parameters() if p.requires_grad])
    else:
        model.fusion.eval()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    if args.disable_class_weights:
        loss_fn = nn.CrossEntropyLoss()
    else:
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
        "val_risky_recall": [],
        "val_safe_recall": [],
        "val_decision_threshold": [],
    }
    best_val_score = -1.0
    best_payload = None

    for epoch in range(args.epochs):
        head.train()
        total_loss = 0.0
        total = 0
        correct = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}", leave=False)
        for batch in progress:
            if use_fused_cache:
                fused, labels = batch
                fused = fused.to(device)
            else:
                images, labels, prompts = batch
                fused = compute_fused_batch(model, images, prompts, train_fusion=args.train_fusion)
            labels = labels.to(device)
            logits, _ = head(fused)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pred = torch.argmax(logits, dim=-1)
            total_loss += float(loss.item())
            total += labels.size(0)
            correct += int((pred == labels).sum().item())
            progress.set_postfix(loss=f"{total_loss / max(1, progress.n + 1):.4f}", acc=f"{correct / max(1, total):.3f}")

        train_loss = total_loss / max(1, len(train_loader))
        train_acc = correct / max(1, total)
        if use_fused_cache:
            val_metrics_default = evaluate_fused(
                head,
                val_loader,
                loss_fn,
                device,
                decision_threshold=None,
            )
        else:
            val_metrics_default = evaluate(
                model,
                head,
                val_loader,
                loss_fn,
                device,
                train_fusion=args.train_fusion,
                decision_threshold=None,
            )
        decision_threshold, val_metrics = select_decision_threshold(
            risky_probabilities=val_metrics_default["risky_probabilities"],
            labels=[
                sample["label_index"]
                for sample in val_ds.samples
            ],
            target_risky_recall=args.target_risky_recall,
            min_safe_recall=args.min_safe_recall,
        )
        val_metrics["loss"] = val_metrics_default["loss"]

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(float(val_metrics["loss"]))
        history["val_accuracy"].append(float(val_metrics["accuracy"]))
        history["val_macro_f1"].append(float(val_metrics["macro_f1"]))
        history["val_risky_recall"].append(float(val_metrics["risky_recall"]))
        history["val_safe_recall"].append(float(val_metrics["safe_recall"]))
        history["val_decision_threshold"].append(float(decision_threshold))

        print(
            f"[Epoch {epoch + 1:02d}] "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.3f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.3f} "
            f"val_macro_f1={val_metrics['macro_f1']:.3f} "
            f"val_risky_recall={val_metrics['risky_recall']:.3f} "
            f"threshold={decision_threshold:.3f}"
        )

        recall_met = float(val_metrics["risky_recall"]) >= args.target_risky_recall
        safe_floor_met = float(val_metrics["safe_recall"]) >= args.min_safe_recall
        val_score = (
            (1.0 if recall_met and safe_floor_met else 0.0) * 10.0
            + float(val_metrics["macro_f1"])
            + float(val_metrics["risky_f1"])
        )

        if val_score > best_val_score:
            best_val_score = val_score
            best_val_metrics = {
                key: value
                for key, value in val_metrics.items()
                if key != "risky_probabilities"
            }
            best_payload = {
                "state_dict": head.state_dict(),
                "label_to_index": BINARY_LABEL_TO_INDEX,
                "index_to_label": BINARY_INDEX_TO_LABEL,
                "decision_threshold": float(decision_threshold),
                "val_metrics": best_val_metrics,
                "train_config": {
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "binary": True,
                    "caption_text_enabled": not args.disable_caption_text,
                    "target_risky_recall": args.target_risky_recall,
                    "min_safe_recall": args.min_safe_recall,
                    "risky_sampler_boost": args.risky_sampler_boost,
                },
            }
            os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
            torch.save(best_payload, args.checkpoint)
            print(f"  Saved best checkpoint to {args.checkpoint}")

    if best_payload is None:
        raise RuntimeError("Training finished without a valid checkpoint.")

    head.load_state_dict(best_payload["state_dict"])
    if use_fused_cache:
        test_metrics_raw = evaluate_fused(
            head,
            test_loader,
            loss_fn,
            device,
            decision_threshold=float(best_payload["decision_threshold"]),
        )
    else:
        test_metrics_raw = evaluate(
            model,
            head,
            test_loader,
            loss_fn,
            device,
            train_fusion=args.train_fusion,
            decision_threshold=float(best_payload["decision_threshold"]),
        )
    test_metrics = {
        key: value
        for key, value in test_metrics_raw.items()
        if key != "risky_probabilities"
    }

    report = {
        "model": "SafetyHead",
        "task": "Binary Accident Risk Classification",
        "device": device,
        "classes": ["SAFE (SAFE+MEDIUM)", "RISKY (HIGH+CRITICAL)"],
        "train_jsonl": args.train_jsonl,
        "val_jsonl": args.val_jsonl,
        "test_jsonl": args.test_jsonl,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "class_weights": [float(x) for x in class_weights.cpu().tolist()],
        "best_val_score": best_val_score,
        "decision_threshold": float(best_payload["decision_threshold"]),
        "target_risky_recall": args.target_risky_recall,
        "min_safe_recall": args.min_safe_recall,
        "history": history,
        "best_val_metrics": best_payload["val_metrics"],
        "test_metrics": test_metrics,
        "checkpoint": args.checkpoint,
        "train_fusion": bool(args.train_fusion),
        "feature_cache_enabled": bool(use_fused_cache),
        "weighted_sampler": not bool(args.disable_weighted_sampler),
        "risky_sampler_boost": args.risky_sampler_boost,
        "class_weights_enabled": not bool(args.disable_class_weights),
        "caption_checkpoint": args.caption_checkpoint,
    }
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("\n" + "-" * 80)
    print("BINARY TRAINING COMPLETE")
    print("-" * 80)
    print(f"Decision threshold: {float(best_payload['decision_threshold']):.3f}")
    print(f"Best val macro F1: {float(best_payload['val_metrics']['macro_f1']):.3f}")
    print(f"Best val risky recall: {float(best_payload['val_metrics']['risky_recall']):.3f}")
    print(f"Test accuracy: {float(test_metrics['accuracy']):.3f}")
    print(f"Test macro F1: {float(test_metrics['macro_f1']):.3f}")
    print(f"Test risky recall: {float(test_metrics['risky_recall']):.3f}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Report: {args.report}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train binary safety head from JSONL splits.")
    parser.add_argument("--project-root", type=str, default=".", help="Project root directory")
    parser.add_argument("--train-jsonl", type=str, default="data/splits/safety_train.jsonl", help="Training split JSONL")
    parser.add_argument("--val-jsonl", type=str, default="data/splits/safety_val.jsonl", help="Validation split JSONL")
    parser.add_argument("--test-jsonl", type=str, default="data/splits/safety_test.jsonl", help="Test split JSONL")
    parser.add_argument(
        "--caption-jsonl",
        type=str,
        default="data/annotations/safety_captions_descriptive.jsonl",
        help="Optional caption JSONL used to enrich prompts",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--disable-caption-text", action="store_true", help="Disable caption-enriched prompts")
    parser.add_argument("--disable-weighted-sampler", action="store_true", help="Disable weighted random sampling")
    parser.add_argument("--disable-class-weights", action="store_true", help="Disable class-weighted loss")
    parser.add_argument("--risky-sampler-boost", type=float, default=2.0, help="Extra sampling multiplier for RISKY examples")
    parser.add_argument("--target-risky-recall", type=float, default=0.7, help="Validation risky recall target")
    parser.add_argument("--min-safe-recall", type=float, default=0.3, help="Minimum validation safe recall when choosing threshold")
    parser.add_argument("--train-fusion", action="store_true", help="Train fusion module jointly with safety head")
    parser.add_argument("--disable-feature-cache", action="store_true", help="Disable fused feature precomputation")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Device")
    parser.add_argument(
        "--caption-checkpoint",
        type=str,
        default="models/checkpoints/minivision_caption_signboard_lr5e5.pt",
        help="Caption checkpoint used to initialize fusion/caption modules",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/checkpoints/minivision_safety.pt",
        help="Path to save the binary checkpoint",
    )
    parser.add_argument(
        "--report",
        type=str,
        default="evaluation/safety_training_binary_v2_report.json",
        help="Path to save the report JSON",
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
    args.caption_checkpoint = make_absolute(project_root, args.caption_checkpoint)
    args.checkpoint = make_absolute(project_root, args.checkpoint)
    args.report = make_absolute(project_root, args.report)

    train(args)
