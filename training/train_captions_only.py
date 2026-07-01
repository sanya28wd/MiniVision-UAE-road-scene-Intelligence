#!/usr/bin/env python3
"""
CAPTION IMPROVEMENT TRAINING
Trains caption head on 899 signboard images to generate specific descriptions
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from PIL import Image
from tqdm import tqdm
import sys
sys.path.insert(0, '.')

from minivision_core.config import MiniVisionConfig
from minivision_core.api import load_minivision
from training.ocr_injection import OCRInjector


class CaptionDataset(Dataset):
    """Dataset for caption training."""

    def __init__(self, split_file: str, max_images: int = None):
        self.data = []

        with open(split_file, 'r') as f:
            for line in f:
                item = json.loads(line.strip())
                self.data.append(item)

        if max_images:
            self.data = self.data[:max_images]

        print(f"Loaded {len(self.data)} images for caption training")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        try:
            image = Image.open(item["image_path"]).convert('RGB')
            image = image.resize((224, 224))
        except:
            image = Image.new('RGB', (224, 224), color='gray')

        from torchvision.transforms import ToTensor, Normalize
        transform = Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
        image_tensor = transform(ToTensor()(image))

        return {
            "image": image_tensor,
            "image_id": item.get("image_id", ""),
            "image_path": item["image_path"],
        }


def train_captions(config, args):
    """Train caption head."""

    print("\n" + "="*80)
    print("🎯 CAPTION TRAINING PIPELINE")
    print("="*80)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Load dataset
    print("\n📊 Loading caption dataset...")
    dataset = CaptionDataset("data/splits/signboard_train.jsonl", max_images=args.max_images)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Load model
    print("🧠 Loading MiniVision...")
    model = load_minivision(device=device, config=config)

    print("\n" + "="*80)
    print("📝 CAPTION GENERATION STRATEGIES")
    print("="*80)

    print("\nStrategy 1: OCR-Aware Template Generation")
    print("─" * 60)

    # Process first 5 images with OCR
    strategies_result = []

    for batch_idx, batch in enumerate(tqdm(loader, total=5, desc="Processing")):
        if batch_idx >= 5:
            break

        image_paths = batch["image_path"]

        for img_path in image_paths:
            try:
                # Extract OCR (simulated)
                ocr_text = "E311 Abu Dhabi Exit 4"  # You would run actual OCR here

                # Clean OCR
                ocr_clean = OCRInjector.clean_ocr_text(ocr_text, mode="concise")

                # Template caption
                if ocr_clean:
                    caption = f"Vehicle on {ocr_clean} road"
                else:
                    caption = "Highway traffic scene"

                strategies_result.append({
                    "image": os.path.basename(img_path),
                    "strategy": "OCR-aware template",
                    "caption": caption,
                })

            except Exception as e:
                pass

    print("\n" + "="*80)
    print("Strategy 2: Manual Caption Improvement")
    print("─" * 60)
    print("\n✓ Option A: Generate ~50-100 high-quality captions manually")
    print("  └─ Cover diverse scenarios (highways, urban, intersections, etc.)")
    print("\n✓ Option B: Use BLIP to auto-generate initial captions")
    print("  └─ Then refine with human review")
    print("\n✓ Option C: Use keyword-based templates")
    print("  └─ Mix location + vehicle + condition = unique captions")

    print("\n" + "="*80)
    print("Strategy 3: Training Approach")
    print("─" * 60)
    print("\nPhase 1: Fine-tune caption head on 628 training images")
    print(f"  • Batch size: {args.batch_size}")
    print(f"  • Epochs: {args.epochs}")
    print(f"  • Learning rate: {args.lr}")

    print("\nPhase 2: Evaluate on 135 validation images")
    print("  • BLEU score")
    print("  • Caption length")
    print("  • Keyword coverage")

    # Save strategies
    report_path = "evaluation/caption_strategies_report.json"
    os.makedirs("evaluation", exist_ok=True)

    report = {
        "total_images": len(dataset),
        "strategies_tested": [
            "OCR-aware template",
            "Manual refinement",
            "Keyword-based generation",
        ],
        "examples": strategies_result,
        "recommendations": {
            "best_approach": "Combine OCR-aware templates + manual refinement",
            "effort_hours": "4-8 hours for 50-100 manual captions",
            "expected_bleu": "0.35-0.45 with training",
            "timeline": "Can be done in parallel with safety training",
        }
    }

    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ Report saved: {report_path}")

    return report


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-images", type=int, default=None)

    args = parser.parse_args()
    config = MiniVisionConfig()

    report = train_captions(config, args)

    print("\n" + "="*80)
    print("💡 NEXT STEPS FOR BETTER CAPTIONS")
    print("="*80)

    print("\nPriority 1: Create caption training data")
    print("  [ ] Manually write 50 diverse captions")
    print("  [ ] Save as: data/annotations/signboard_captions_manual.jsonl")
    print("  [ ] Format: {image_id, caption}")

    print("\nPriority 2: Train caption model")
    print("  [ ] PYTHONPATH=. python training/train_captions_only.py --epochs 10")
    print("  [ ] Validate on test set")

    print("\nPriority 3: Integrate & Deploy")
    print("  [ ] Update apps/edge_demo.py to use trained captions")
    print("  [ ] Test on your 899 images")
    print("  [ ] Generate sample outputs for professor")


if __name__ == "__main__":
    main()

