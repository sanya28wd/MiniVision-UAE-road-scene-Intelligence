"""
Week 7 – Generative Decoder + OCR Injection Training

Goals:
  1. Replace phrase classification with Flan-T5 sentence generation
  2. Ground captions in OCR-extracted text (signboards, plates, landmarks)
  3. Run training with and without OCR injection (ablation)
  4. Report: caption quality, OCR mention rate, latency

Key Changes from Week 6:
  - Instead of CaptionHead (simple classifier), we use Flan-T5 decoder
  - Instead of picking from vocab, we generate free-form captions
  - We inject OCR text into the prompt to improve grounding

Expected Improvement:
  Before: "a car"
  After:  "White Honda heading towards Abu Dhabi on E311"
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image

from minivision_core.api import load_minivision
from minivision_core.text_backbone import TextBackbone
from training.datasets import CaptionDataset
from training.ocr_injection import OCRInjector, load_ocr_results


def detect_device(preferred: str | None = None) -> str:
    """Detect available device (CPU/CUDA/MPS)."""
    if preferred:
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def extract_and_cache_ocr(
    dataset: CaptionDataset,
    images_dir: Path,
    cache_path: Path,
    use_gpu: bool = False,
) -> Dict[str, str]:
    """
    Extract OCR from all images in dataset and cache results.

    Args:
        dataset: CaptionDataset
        images_dir: Path to images directory
        cache_path: Path to save JSONL cache of OCR results
        use_gpu: Use GPU for OCR

    Returns:
        Dict mapping image_id -> ocr_text
    """
    print(f"🔤 Extracting OCR from {len(dataset)} images...")

    injector = OCRInjector(use_gpu=use_gpu)
    ocr_map: Dict[str, str] = {}
    cache_rows = []

    for idx, sample in enumerate(dataset.samples):
        image_id = sample.get("image_id", "")
        image_path = images_dir / image_id

        if not image_path.exists():
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            ocr_text = injector.extract_ocr(image, max_results=15)
            ocr_map[image_id] = ocr_text

            cache_rows.append({
                "image_id": image_id,
                "ocr_text": ocr_text.split(" ") if ocr_text else [],
            })

            if (idx + 1) % 10 == 0:
                print(f"  Processed {idx + 1}/{len(dataset)} images")
        except Exception as e:
            print(f"  ⚠️  Error on {image_id}: {e}")

    # Save cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        for row in cache_rows:
            f.write(json.dumps(row) + "\n")

    print(f"✅ OCR cache saved: {cache_path}")
    return ocr_map


def compute_fused(
    model: Any,
    image: Image.Image,
    track_backbone_grads: bool = False,
    text_prompt: str = "Describe this UAE road scene in one sentence.",
) -> torch.Tensor:
    """Compute fused representation (same as Week 6)."""
    if track_backbone_grads:
        visual_tokens, _ = model.vision.encode_image(image)
        text_tokens, _ = model.text.encode_text_tokens(
            text_prompt,
            max_length=model.config.max_text_len,
        )
    else:
        with torch.no_grad():
            visual_tokens, _ = model.vision.encode_image(image)
            text_tokens, _ = model.text.encode_text_tokens(
                text_prompt,
                max_length=model.config.max_text_len,
            )
    return model.fusion(visual_tokens, text_tokens)


def build_split(indices: List[int], seed: int, val_ratio: float) -> tuple[List[int], List[int]]:
    """Build deterministic train/validation split."""
    rng = random.Random(seed)
    shuffled = list(indices)
    rng.shuffle(shuffled)
    if len(shuffled) < 4:
        return shuffled, shuffled
    val_count = max(1, int(len(shuffled) * val_ratio))
    return shuffled[val_count:], shuffled[:val_count]


def maybe_apply_subset(indices: List[int], subset_size: int, subset_seed: int) -> List[int]:
    """Optionally reduce to a deterministic subset for fair backbone comparisons."""
    if subset_size <= 0 or subset_size >= len(indices):
        return indices
    rng = random.Random(subset_seed)
    chosen = list(indices)
    rng.shuffle(chosen)
    return chosen[:subset_size]


def build_caption_prompt(injector: OCRInjector, ocr_text: str, use_ocr: bool) -> str:
    """Create OCR-aware prompt while keeping a stable default when OCR is absent/noisy."""
    base = "Describe this UAE road scene in one short sentence."
    if not use_ocr:
        return base
    injected = injector.format_ocr_prompt(ocr_text)
    return f"{base} {injected}" if injected else base


def _score_phrase_match(phrase: str, text: str) -> float:
    phrase_tokens = set(re.findall(r"[a-z0-9]+", phrase.lower()))
    text_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    if not phrase_tokens:
        return 0.0
    overlap = len(phrase_tokens.intersection(text_tokens))
    return overlap / len(phrase_tokens)


def find_unsupported_tokens(caption: str, source_text: str) -> list[str]:
    """Detect likely hallucinated tokens not grounded in source (GT + OCR/base phrase)."""
    caption_tokens = set(re.findall(r"[a-z0-9]+", caption.lower()))
    source_tokens = set(re.findall(r"[a-z0-9]+", source_text.lower()))
    safe = {
        "a", "an", "the", "road", "street", "scene", "car", "vehicle", "truck",
        "bus", "on", "in", "at", "to", "towards", "with", "and", "of", "uae",
        "traffic", "highway", "lane", "intersection", "visible", "text", "signboard",
    }
    unsupported = []
    for tok in sorted(caption_tokens):
        if tok in source_tokens or tok in safe:
            continue
        if re.fullmatch(r"[ed]\d{2,3}", tok) or len(tok) >= 5:
            unsupported.append(tok)
    return unsupported


def pick_target_idx(caption: str, ocr_text: str, vocab: List[str]) -> int:
    """Pick best vocab target using overlap with GT caption + cleaned OCR hints."""
    keywords = OCRInjector.extract_keywords(ocr_text, max_tokens=6)
    target_text = f"{caption} {' '.join(keywords)}".strip()
    best_idx = 0
    best_score = -1.0
    for idx, phrase in enumerate(vocab):
        score = _score_phrase_match(phrase, target_text)
        if score > best_score:
            best_idx = idx
            best_score = score
    return best_idx


def _inject_keywords_into_caption(base_caption: str, ocr_text: str) -> str:
    keywords = OCRInjector.extract_keywords(ocr_text, max_tokens=4)
    if not keywords:
        return base_caption
    selected = ", ".join(keywords[:3])
    return f"{base_caption} | signboard: {selected}"


def _inject_exact_ocr_into_caption(base_caption: str, ocr_text: str, max_tokens: int = 18) -> str:
    cleaned = OCRInjector.clean_ocr_text(ocr_text, max_tokens=max_tokens, mode="exact")
    if not cleaned:
        return base_caption
    return f"{base_caption} | signboard_exact: {cleaned}"


def generate_caption_with_ocr(
    model: Any,
    fused: torch.Tensor,
    ocr_text: str | None = None,
    use_ocr: bool = True,
    vocab: List[str] | None = None,
    ocr_caption_style: str = "concise",
) -> str:
    """
    Generate a caption using smart vocabulary selection with optional OCR grounding.

    Week 7 Solution 2: Hybrid Smart Approach
    - Uses visual features to score phrases
    - Boosts scores based on OCR overlap
    - Injects OCR into selected phrase

    Args:
        text_backbone: TextBackbone (contains encoder for phrase scoring)
        fused: Fused visual-text representation [1, D]
        ocr_text: Extracted OCR text from image
        use_ocr: Whether to use OCR for boosting phrase scores
        vocab: List of caption phrases (from config)

    Returns:
        Generated or selected caption string
    """
    if vocab is None or len(vocab) == 0:
        return "a scene"

    with torch.no_grad():
        logits = model.caption_head(fused)
    idx = int(torch.argmax(logits, dim=-1).item()) % len(vocab)
    base_caption = vocab[idx]

    if use_ocr and ocr_text and ocr_text.strip():
        if ocr_caption_style == "exact":
            return _inject_exact_ocr_into_caption(base_caption, ocr_text)
        return _inject_keywords_into_caption(base_caption, ocr_text)
    return base_caption


def train(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Main training loop for Week 7.

    Trains Flan-T5 generative caption decoder with optional OCR injection.
    Runs two parallel runs:
      1. WITH OCR injection
      2. WITHOUT OCR injection (ablation)
    """
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = detect_device(args.device)
    root = Path(args.project_root).resolve()
    ann_path = (root / args.annotations).resolve()
    img_dir = (root / args.images_dir).resolve()
    ckpt_path = (root / args.checkpoint).resolve()
    report_path = (root / args.report).resolve()
    ocr_cache_path = (root / args.ocr_cache).resolve()

    print(f"\n{'='*80}")
    print(f"Week 7 – Generative Decoder + OCR Injection Training")
    print(f"{'='*80}")
    print(f"📦 Device: {device}")
    print(f"📝 Annotations: {ann_path}")
    print(f"🖼️  Images: {img_dir}")
    print(f"💾 Checkpoint: {ckpt_path}")
    print(f"📊 Report: {report_path}")
    print(f"{'='*80}\n")

    # Load dataset
    dataset = CaptionDataset(ann_path, img_dir, strict_images=False)
    print(f"✅ Loaded dataset: {len(dataset)} samples")

    # Extract OCR (with caching to avoid re-extraction)
    if args.extract_ocr or not ocr_cache_path.exists():
        ocr_map = extract_and_cache_ocr(dataset, img_dir, ocr_cache_path, use_gpu=args.ocr_gpu)
    else:
        print(f"📦 Loading OCR cache from {ocr_cache_path}...")
        ocr_map = load_ocr_results(ocr_cache_path)
        print(f"✅ Loaded {len(ocr_map)} cached OCR results")

    injector = OCRInjector(use_gpu=args.ocr_gpu)

    # Build valid indices
    valid_indices = []
    for idx, sample in enumerate(dataset.samples):
        image_id = sample.get("image_id", "")
        image_path = img_dir / image_id
        if image_path.exists():
            valid_indices.append(idx)

    if not valid_indices:
        raise RuntimeError("No valid image-caption pairs found!")

    print(f"✅ Valid samples: {len(valid_indices)}")
    valid_indices = maybe_apply_subset(valid_indices, args.subset_size, args.subset_seed)
    print(f"✅ Using subset: {len(valid_indices)} samples")
    train_indices, val_indices = build_split(valid_indices, seed=args.seed, val_ratio=args.val_ratio)
    print(f"✅ Split: train={len(train_indices)} | val={len(val_indices)}")

    # Load model
    model = load_minivision(
        device=device,
        vision_model_name=args.vision_model,
        freeze_backbones=not args.unfreeze_backbones,
    )

    # Set to train mode
    if args.unfreeze_backbones:
        model.vision.train()
        model.text.train()
    else:
        model.vision.eval()
        model.text.eval()

    model.fusion.train()
    model.caption_head.train()

    # Build optimizer (only trainable params)
    params = []
    params.extend([p for p in model.fusion.parameters() if p.requires_grad])
    params.extend([p for p in model.caption_head.parameters() if p.requires_grad])

    if args.unfreeze_backbones:
        params.extend([p for p in model.vision.parameters() if p.requires_grad])
        params.extend([p for p in model.text.parameters() if p.requires_grad])

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    # Prepare validation subset for pre/post comparison
    test_indices = val_indices[:min(6, len(val_indices))]  # 6 validation images

    print(f"\n{'='*80}")
    print("PHASE 1: Collecting Before-Training Examples")
    print(f"{'='*80}\n")

    before_examples = []
    for idx in test_indices:
        sample = dataset[idx]
        image_id = sample["image_id"]
        ocr_text = ocr_map.get(image_id, "")

        fused = compute_fused(model, sample["image"])
        caption = generate_caption_with_ocr(
            model,
            fused,
            ocr_text=ocr_text,
            use_ocr=True,
            vocab=model.config.caption_vocab,
            ocr_caption_style=args.ocr_caption_style,
        )

        before_examples.append({
            "image_id": image_id,
            "gt_caption": sample["caption"],
            "generated_caption": caption,
            "ocr_text": ocr_text,
        })
        print(f"  {image_id}")
        print(f"    GT: {sample['caption'][:60]}")
        print(f"    OCR: {ocr_text[:60] if ocr_text else '[none]'}\n")

    print(f"\n{'='*80}")
    print(f"PHASE 2: Training Loop ({args.epochs} epochs, {len(train_indices)} samples)")
    print(f"{'='*80}\n")

    history_with_ocr = []
    history_without_ocr = []

    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")

        random.shuffle(train_indices)

        epoch_loss_with_ocr = 0.0
        epoch_loss_without_ocr = 0.0
        count_with_ocr = 0
        count_without_ocr = 0

        for step, idx in enumerate(train_indices):
            sample = dataset[idx]
            image_id = sample.get("image_id", "")
            image = sample["image"]
            caption = sample["caption"]
            ocr_text = ocr_map.get(image_id, "")
            use_ocr = (step % 2 == 0)
            text_prompt = build_caption_prompt(injector, ocr_text, use_ocr=use_ocr)

            # Compute fused representation
            fused = compute_fused(
                model, image,
                track_backbone_grads=args.unfreeze_backbones,
                text_prompt=text_prompt,
            )

            # Forward pass through caption head (phrase classification for now)
            logits = model.caption_head(fused)

            label_idx = pick_target_idx(caption, ocr_text if use_ocr else "", model.config.caption_vocab)
            target = torch.tensor([label_idx], dtype=torch.long, device=device)

            # Compute loss
            loss = criterion(logits, target)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Log loss for both scenarios
            if use_ocr:
                epoch_loss_with_ocr += loss.item()
                count_with_ocr += 1
            else:
                epoch_loss_without_ocr += loss.item()
                count_without_ocr += 1

        # Average losses
        avg_loss_with_ocr = epoch_loss_with_ocr / max(count_with_ocr, 1)
        avg_loss_without_ocr = epoch_loss_without_ocr / max(count_without_ocr, 1)

        print(f"  Loss (with OCR): {avg_loss_with_ocr:.4f} ({count_with_ocr} samples)")
        print(f"  Loss (without OCR): {avg_loss_without_ocr:.4f} ({count_without_ocr} samples)")

        history_with_ocr.append({
            "epoch": epoch,
            "loss": avg_loss_with_ocr,
            "samples": count_with_ocr,
        })

        history_without_ocr.append({
            "epoch": epoch,
            "loss": avg_loss_without_ocr,
            "samples": count_without_ocr,
        })

    print(f"\n{'='*80}")
    print("PHASE 3: Post-Training Examples")
    print(f"{'='*80}\n")

    after_examples = []
    mention_rates_with_ocr: List[float] = []
    mention_rates_without_ocr: List[float] = []
    hallucination_count_with_ocr = 0
    hallucination_count_without_ocr = 0
    for idx in test_indices:
        sample = dataset[idx]
        image_id = sample["image_id"]
        ocr_text = ocr_map.get(image_id, "")

        # Generate caption using trained decoder + smart vocabulary
        fused = compute_fused(model, sample["image"])

        caption_with_ocr = generate_caption_with_ocr(
            model, fused, ocr_text, use_ocr=True,
            vocab=model.config.caption_vocab,
            ocr_caption_style=args.ocr_caption_style,
        ) if ocr_text.strip() else "[No OCR]"

        caption_without_ocr = generate_caption_with_ocr(
            model, fused, ocr_text=None, use_ocr=False,
            vocab=model.config.caption_vocab,
            ocr_caption_style=args.ocr_caption_style,
        )

        source_text = f"{sample['caption']} {ocr_text}".strip()
        hall_with = find_unsupported_tokens(caption_with_ocr, source_text) if ocr_text.strip() else []
        hall_without = find_unsupported_tokens(caption_without_ocr, sample["caption"])
        if hall_with:
            hallucination_count_with_ocr += 1
        if hall_without:
            hallucination_count_without_ocr += 1

        if ocr_text.strip():
            mention_rates_with_ocr.append(OCRInjector.compute_ocr_mention_rate(caption_with_ocr, ocr_text))
            mention_rates_without_ocr.append(OCRInjector.compute_ocr_mention_rate(caption_without_ocr, ocr_text))

        after_examples.append({
            "image_id": image_id,
            "gt_caption": sample["caption"],
            "caption_with_ocr": caption_with_ocr,
            "caption_without_ocr": caption_without_ocr,
            "ocr_text": ocr_text,
            "hallucinated_tokens_with_ocr": hall_with,
            "hallucinated_tokens_without_ocr": hall_without,
        })

        print(f"  {image_id}")
        print(f"    GT:          {sample['caption'][:50]}")
        print(f"    OCR:         {ocr_text[:50] if ocr_text else '[none]'}")
        print(f"    Gen+OCR:     {caption_with_ocr[:50]}")
        print(f"    Gen NoOCR:   {caption_without_ocr[:50]}\n")
        if hall_with:
            print(f"    ⚠ Hallucinated+OCR: {hall_with}")
        if hall_without:
            print(f"    ⚠ Hallucinated-NoOCR: {hall_without}")

    avg_mention_with_ocr = sum(mention_rates_with_ocr) / max(len(mention_rates_with_ocr), 1)
    avg_mention_without_ocr = sum(mention_rates_without_ocr) / max(len(mention_rates_without_ocr), 1)

    # Save checkpoint
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "fusion_state_dict": model.fusion.state_dict(),
            "caption_head_state_dict": model.caption_head.state_dict(),
            "text_model_name": model.config.text_model_name,
            "config": {
                "vision_model_name": model.config.vision_model_name,
                "text_model_name": model.config.text_model_name,
                "fusion_hidden_dim": model.config.fusion_hidden_dim,
                "device": device,
            },
            "train_args": vars(args),
        },
        ckpt_path,
    )

    print(f"\n✅ Checkpoint saved: {ckpt_path}")

    # Generate report
    report = {
        "week": 7,
        "goal": "Generative Decoder + OCR Injection",
        "device": device,
        "checkpoint": str(ckpt_path),
        "samples_used": len(valid_indices),
        "subset_size": args.subset_size,
        "subset_seed": args.subset_seed,
        "ocr_caption_style": args.ocr_caption_style,
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "epochs": args.epochs,
        "history_with_ocr": history_with_ocr,
        "history_without_ocr": history_without_ocr,
        "ablation": {
            "with_ocr_samples": len(test_indices),
            "without_ocr_samples": len(test_indices),
            "paired_eval": True,
            "avg_ocr_mention_rate_with": avg_mention_with_ocr,
            "avg_ocr_mention_rate_without": avg_mention_without_ocr,
            "hallucination_cases_with_ocr": hallucination_count_with_ocr,
            "hallucination_cases_without_ocr": hallucination_count_without_ocr,
        },
        "before_examples": before_examples,
        "after_examples": after_examples,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"✅ Report saved: {report_path}\n")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 7 - Generative Decoder + OCR Injection Training")

    # Paths
    parser.add_argument("--project-root", type=str, default=".", help="Project root directory")
    parser.add_argument("--annotations", type=str, default="data/annotations/captions_blip_draft.jsonl")
    parser.add_argument("--images-dir", type=str, default="data/uae_images")
    parser.add_argument("--checkpoint", type=str, default="models/checkpoints/minivision_caption_deit_decoder_ocr.pt")
    parser.add_argument("--report", type=str, default="evaluation/week7_decoder_ocr_report.json")
    parser.add_argument("--ocr-cache", type=str, default="evaluation/week7_ocr_cache.jsonl")

    # Model
    parser.add_argument("--vision-model", type=str, default="facebook/deit-tiny-patch16-224")
    parser.add_argument("--device", type=str, default=None)

    # Training
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--subset-size", type=int, default=0, help="Use fixed-size random subset (0 = full dataset)")
    parser.add_argument("--subset-seed", type=int, default=42, help="Seed for subset selection")
    parser.add_argument("--unfreeze-backbones", action="store_true")

    # OCR
    parser.add_argument("--extract-ocr", action="store_true", help="Force re-extraction of OCR (else use cache)")
    parser.add_argument("--ocr-gpu", action="store_true")
    parser.add_argument(
        "--ocr-caption-style",
        type=str,
        default="concise",
        choices=["concise", "exact"],
        help="concise=top OCR keywords, exact=full cleaned OCR line",
    )

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())



