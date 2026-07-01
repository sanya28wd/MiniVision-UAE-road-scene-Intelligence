from __future__ import annotations

import argparse
import difflib
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from minivision_core.api import load_minivision
from training.datasets import CaptionDataset


def detect_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def simple_tokens(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    return {tok for tok in cleaned.split() if tok}


def make_vocab_token_sets(vocab: list[str]) -> list[set[str]]:
    return [simple_tokens(v) for v in vocab]


def _score_token_overlap(caption_tokens: set[str], vocab_tokens: set[str]) -> float:
    if not caption_tokens or not vocab_tokens:
        return 0.0
    overlap = len(caption_tokens & vocab_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(vocab_tokens)
    recall = overlap / len(caption_tokens)
    if precision + recall == 0.0:
        return 0.0
    return (2.0 * precision * recall) / (precision + recall)


def find_fallback_vocab_idx(vocab: list[str]) -> int:
    preferred_phrases = [
        "a road with traffic",
        "traffic flow on road",
        "a highway",
        "a road",
        "a scene",
    ]
    lowered = [phrase.lower().strip() for phrase in vocab]
    for preferred in preferred_phrases:
        if preferred in lowered:
            return lowered.index(preferred)
    return 0


def caption_to_label(caption: str, vocab: list[str], vocab_token_sets: list[set[str]], fallback_idx: int) -> int:
    cap_tokens = simple_tokens(caption)
    if not cap_tokens:
        return fallback_idx

    best_idx = fallback_idx
    best_score = -1.0
    for idx, vocab_tokens in enumerate(vocab_token_sets):
        if not vocab_tokens:
            continue
        score = _score_token_overlap(cap_tokens, vocab_tokens)
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_score > 0.0:
        return best_idx

    # Fallback: when token overlap fails (OCR noise, style mismatch), choose
    # closest phrase by character similarity instead of always class 0.
    caption_text = str(caption).lower().strip()
    sim_best_idx = fallback_idx
    sim_best = -1.0
    for idx, phrase in enumerate(vocab):
        ratio = difflib.SequenceMatcher(None, caption_text, phrase.lower()).ratio()
        if ratio > sim_best:
            sim_best = ratio
            sim_best_idx = idx
    return sim_best_idx


def export_strong_captions(args: argparse.Namespace, root: Path, checkpoint_path: Path) -> None:
    script_path = (root / "scripts" / "generate_strong_uae_captions.py").resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"Missing export script: {script_path}")

    output_path = (root / args.post_export_output).resolve()
    report_path = (root / args.post_export_report).resolve()
    images_dir = str(args.post_export_images_dir)
    ocr_cache = str(args.post_export_ocr_cache)

    cmd = [
        sys.executable,
        str(script_path),
        "--project-root",
        str(root),
        "--images-dir",
        images_dir,
        "--ocr-cache",
        ocr_cache,
        "--checkpoint",
        str(checkpoint_path),
        "--output",
        str(output_path),
        "--report",
        str(report_path),
        "--ocr-style",
        str(args.post_export_ocr_style),
        "--rewriter-provider",
        str(args.post_export_rewriter_provider),
    ]
    if str(args.post_export_rewriter_model).strip():
        cmd.extend(["--rewriter-model", str(args.post_export_rewriter_model).strip()])
    if bool(args.post_export_strict_grounding):
        cmd.append("--strict-grounding")

    print("Running post-training caption export...")
    subprocess.run(cmd, check=True)
    print(f"Saved exported captions: {output_path}")
    print(f"Saved export report: {report_path}")


def compute_fused(model: Any, image: Image.Image, track_backbone_grads: bool = False) -> torch.Tensor:
    if track_backbone_grads:
        visual_tokens, _ = model.vision.encode_image(image)
        text_tokens, _ = model.text.encode_text_tokens(
            "describe this image",
            max_length=model.config.max_text_len,
        )
    else:
        with torch.no_grad():
            visual_tokens, _ = model.vision.encode_image(image)
            text_tokens, _ = model.text.encode_text_tokens(
                "describe this image",
                max_length=model.config.max_text_len,
            )
    return model.fusion(visual_tokens, text_tokens)


def predict_vocab_idx(model: Any, image: Image.Image) -> int:
    model.fusion.eval()
    model.caption_head.eval()
    with torch.no_grad():
        fused = compute_fused(model, image)
        logits = model.caption_head(fused)
        return int(torch.argmax(logits, dim=-1).item())


def build_valid_indices(dataset: CaptionDataset) -> tuple[list[int], int]:
    valid: list[int] = []
    skipped = 0
    for idx, row in enumerate(dataset.samples):
        image_id = row.get("image_id", "")
        image_path = dataset.images_dir / image_id
        if image_path.exists():
            valid.append(idx)
        else:
            skipped += 1
    return valid, skipped


def resolve_subset_indices(valid_indices: list[int], args: argparse.Namespace, root: Path) -> tuple[list[int], str]:
    subset_size = args.subset_size if args.subset_size > 0 else len(valid_indices)
    subset_size = min(subset_size, len(valid_indices))

    subset_file = (root / args.subset_file).resolve() if args.subset_file else None
    if subset_file and subset_file.exists():
        with subset_file.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        loaded = payload.get("indices", []) if isinstance(payload, dict) else []
        loaded = [int(i) for i in loaded if int(i) in set(valid_indices)]
        if not loaded:
            raise RuntimeError(f"Subset file has no usable indices: {subset_file}")
        return loaded[:subset_size], f"loaded:{subset_file}"

    rng = random.Random(args.subset_seed)
    pool = list(valid_indices)
    rng.shuffle(pool)
    chosen = pool[:subset_size]

    if subset_file:
        subset_file.parent.mkdir(parents=True, exist_ok=True)
        with subset_file.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "indices": chosen,
                    "subset_size": subset_size,
                    "subset_seed": args.subset_seed,
                },
                f,
                indent=2,
            )
        source = f"created:{subset_file}"
    else:
        source = "generated_in_memory"

    return chosen, source


def train(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = detect_device(args.device)
    root = Path(args.project_root).resolve()
    ann_path = (root / args.annotations).resolve()
    img_dir = (root / args.images_dir).resolve()
    ckpt_path = (root / args.checkpoint).resolve()
    report_path = (root / args.report).resolve()

    dataset = CaptionDataset(ann_path, img_dir, strict_images=False)
    valid_indices, skipped_missing = build_valid_indices(dataset)
    if not valid_indices:
        raise RuntimeError("No valid image-caption pairs found. Check annotation/image paths.")

    if args.max_samples > 0 and args.subset_size == 0:
        # Backward-compatible path for older commands.
        valid_indices = valid_indices[: args.max_samples]

    valid_indices, subset_source = resolve_subset_indices(valid_indices, args, root)

    model = load_minivision(
        device=device,
        vision_model_name=args.vision_model,
        freeze_backbones=not args.unfreeze_backbones,
    )

    if args.use_clip_vocab:
        model.config.caption_vocab = [
            "a dubai road scene",
            "a highway with direction signboards",
            "a parked car with a visible number plate",
            "an urban street with traffic",
            "a city landmark in the uae",
            "a public place with people",
            "an indoor mall or station scene",
            "a landscape or skyline view",
        ]
        # Recreate the head with new vocab size.
        from minivision_core.heads import CaptionHead

        model.caption_head = CaptionHead(
            hidden_dim=model.config.fusion_hidden_dim,
            vocab_size=len(model.config.caption_vocab),
        ).to(device)

    vocab_token_sets = make_vocab_token_sets(model.config.caption_vocab)
    fallback_idx = find_fallback_vocab_idx(model.config.caption_vocab)
    label_indices = [
        caption_to_label(
            caption=str(dataset.samples[idx].get("caption", "")),
            vocab=model.config.caption_vocab,
            vocab_token_sets=vocab_token_sets,
            fallback_idx=fallback_idx,
        )
        for idx in valid_indices
    ]
    label_counts = Counter(label_indices)

    params = []
    params.extend([p for p in model.fusion.parameters() if p.requires_grad])
    params.extend([p for p in model.caption_head.parameters() if p.requires_grad])

    if args.unfreeze_backbones:
        params.extend([p for p in model.vision.parameters() if p.requires_grad])
        params.extend([p for p in model.text.parameters() if p.requires_grad])

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    preview_indices = valid_indices[: min(args.preview_samples, len(valid_indices))]
    preview_before = []
    for idx in preview_indices:
        sample = dataset[idx]
        pred_idx = predict_vocab_idx(model, sample["image"])
        preview_before.append(
            {
                "image_id": sample["image_id"],
                "gt_caption": sample["caption"],
                "pred_phrase": model.config.caption_vocab[pred_idx],
            }
        )

    history: list[dict[str, float]] = []

    if args.unfreeze_backbones:
        model.vision.train()
        model.text.train()
    else:
        model.vision.eval()
        model.text.eval()
    model.fusion.train()
    model.caption_head.train()

    for epoch in range(1, args.epochs + 1):
        random.shuffle(valid_indices)
        running_loss = 0.0
        running_correct = 0
        total = 0

        for idx in valid_indices:
            sample = dataset[idx]
            label_idx = caption_to_label(
                caption=sample["caption"],
                vocab=model.config.caption_vocab,
                vocab_token_sets=vocab_token_sets,
                fallback_idx=fallback_idx,
            )
            target = torch.tensor([label_idx], dtype=torch.long, device=device)

            fused = compute_fused(model, sample["image"], track_backbone_grads=args.unfreeze_backbones)
            logits = model.caption_head(fused)
            loss = criterion(logits, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pred = int(torch.argmax(logits, dim=-1).item())
            running_correct += int(pred == label_idx)
            running_loss += float(loss.item())
            total += 1

        epoch_loss = running_loss / max(total, 1)
        epoch_acc = running_correct / max(total, 1)
        history.append({"epoch": epoch, "loss": epoch_loss, "acc": epoch_acc})
        print(f"[epoch {epoch}] loss={epoch_loss:.4f} acc={epoch_acc:.4f} samples={total}")

    preview_after = []
    for idx in preview_indices:
        sample = dataset[idx]
        pred_idx = predict_vocab_idx(model, sample["image"])
        preview_after.append(
            {
                "image_id": sample["image_id"],
                "gt_caption": sample["caption"],
                "pred_phrase": model.config.caption_vocab[pred_idx],
            }
        )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "fusion_state_dict": model.fusion.state_dict(),
            "caption_head_state_dict": model.caption_head.state_dict(),
            "config": {
                "vision_model_name": model.config.vision_model_name,
                "text_model_name": model.config.text_model_name,
                "fusion_hidden_dim": model.config.fusion_hidden_dim,
                "caption_vocab": model.config.caption_vocab,
                "device": device,
            },
            "train_args": vars(args),
            "history": history,
        },
        ckpt_path,
    )

    report = {
        "device": device,
        "annotations": str(ann_path),
        "images_dir": str(img_dir),
        "checkpoint": str(ckpt_path),
        "samples_used": len(valid_indices),
        "subset_source": subset_source,
        "subset_size": len(valid_indices),
        "subset_seed": args.subset_seed,
        "subset_file": args.subset_file,
        "skipped_missing_images": skipped_missing,
        "fallback_vocab_idx": fallback_idx,
        "label_unique_count": len(label_counts),
        "label_distribution_top10": [
            {
                "label_idx": int(label_idx),
                "phrase": model.config.caption_vocab[int(label_idx)],
                "count": int(count),
            }
            for label_idx, count in label_counts.most_common(10)
        ],
        "history": history,
        "before": preview_before,
        "after": preview_after,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved report: {report_path}")
    if bool(args.post_export_strong_captions):
        export_strong_captions(args=args, root=root, checkpoint_path=ckpt_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 6 captioning prototype training loop.")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--annotations", type=str, default="data/annotations/captions_blip_draft.jsonl")
    parser.add_argument("--images-dir", type=str, default="data/uae_images")
    parser.add_argument("--checkpoint", type=str, default="models/checkpoints/minivision_caption.pt")
    parser.add_argument("--report", type=str, default="evaluation/week6_captioning_report.json")
    parser.add_argument("--vision-model", type=str, default="facebook/deit-tiny-patch16-224")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means use all valid samples.")
    parser.add_argument("--preview-samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset-size", type=int, default=48, help="Use a fixed random subset size for fair model comparisons.")
    parser.add_argument("--subset-seed", type=int, default=123, help="Seed used to create the fixed subset.")
    parser.add_argument("--subset-file", type=str, default="evaluation/week6_subset_indices.json", help="JSON file to save/load fixed subset indices.")
    parser.add_argument("--unfreeze-backbones", action="store_true")
    parser.add_argument("--use-clip-vocab", action="store_true")
    parser.add_argument("--post-export-strong-captions", action="store_true", help="Run caption export after training.")
    parser.add_argument("--post-export-images-dir", type=str, default="data/train")
    parser.add_argument("--post-export-ocr-cache", type=str, default="evaluation/ocr_cache_signboards_full_v2.jsonl")
    parser.add_argument("--post-export-output", type=str, default="data/annotations/signboard_captions_inference_strong.jsonl")
    parser.add_argument("--post-export-report", type=str, default="evaluation/signboard_captions_inference_strong_report.json")
    parser.add_argument("--post-export-ocr-style", type=str, default="exact", choices=["concise", "exact"])
    parser.add_argument("--post-export-rewriter-provider", type=str, default="rule", choices=["none", "rule", "ollama"])
    parser.add_argument("--post-export-rewriter-model", type=str, default="")
    parser.add_argument("--post-export-strict-grounding", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
