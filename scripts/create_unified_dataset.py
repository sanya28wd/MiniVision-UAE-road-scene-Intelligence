#!/usr/bin/env python3
"""
Create unified dataset annotations for safety classification + signboard captioning.

Datasets:
1. Safety Dataset: 166 images (21 critical, 27 high, 37 medium, 81 safe)
2. Signboard Dataset: 899 images (train folder)
"""

import json
import os
from pathlib import Path
from typing import Dict, List
import random

def create_safety_annotations():
    """Generate safety_labels.jsonl from folder structure."""
    print("\n" + "="*80)
    print("STEP 1: Creating Safety Dataset Annotations")
    print("="*80)

    safety_root = "data/safety dataset"
    output_file = "data/annotations/safety_labels.jsonl"

    # Risk label mapping
    risk_map = {
        "safe": {"label": "SAFE", "score": 0.9},
        "medium": {"label": "MEDIUM", "score": 0.5},
        "high": {"label": "HIGH", "score": 0.25},
        "critical": {"label": "CRITICAL", "score": 0.05},
    }

    annotations = []
    total_images = 0

    for risk_level, info in risk_map.items():
        folder_path = os.path.join(safety_root, risk_level)
        if not os.path.exists(folder_path):
            print(f"⚠️  Warning: {folder_path} not found")
            continue

        images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        for img_name in images:
            img_path = os.path.join(folder_path, img_name)

            annotation = {
                "image_id": img_name,
                "image_path": img_path,
                "safety_label": info["label"],
                "risk_score": info["score"],
                "classification": risk_level,  # folder name
                "source": "safety_dataset",
            }

            annotations.append(annotation)
            total_images += 1

        print(f"✓ {risk_level.upper()}: {len(images)} images")

    # Write to JSONL
    with open(output_file, 'w') as f:
        for ann in annotations:
            f.write(json.dumps(ann) + '\n')

    print(f"\n✅ Created {output_file}: {total_images} annotations")
    return annotations

def create_signboard_annotations():
    """Generate captions for signboard dataset from train folder."""
    print("\n" + "="*80)
    print("STEP 2: Creating Signboard Dataset Annotations")
    print("="*80)

    train_root = "data/train"
    output_file = "data/annotations/signboard_captions_auto.jsonl"

    if not os.path.exists(train_root):
        print(f"❌ Error: {train_root} not found")
        return []

    images = [f for f in os.listdir(train_root) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    annotations = []
    for img_name in images:
        img_path = os.path.join(train_root, img_name)

        annotation = {
            "image_id": img_name,
            "image_path": img_path,
            "caption": "",  # Will be generated during training
            "source": "signboard_dataset",
            "needs_caption": True,
        }

        annotations.append(annotation)

    # Write to JSONL
    with open(output_file, 'w') as f:
        for ann in annotations:
            f.write(json.dumps(ann) + '\n')

    print(f"✓ train folder: {len(images)} images")
    print(f"\n✅ Created {output_file}: {len(images)} placeholder annotations")
    return annotations

def create_data_splits(safety_annot: List[Dict], signboard_annot: List[Dict]):
    """Create train/val/test splits."""
    print("\n" + "="*80)
    print("STEP 3: Creating Train/Val/Test Splits")
    print("="*80)

    splits_dir = "data/splits"
    os.makedirs(splits_dir, exist_ok=True)

    # Safety dataset splits (70/15/15)
    random.shuffle(safety_annot)
    safety_total = len(safety_annot)
    safety_train_idx = int(0.7 * safety_total)
    safety_val_idx = int(0.85 * safety_total)

    safety_train = safety_annot[:safety_train_idx]
    safety_val = safety_annot[safety_train_idx:safety_val_idx]
    safety_test = safety_annot[safety_val_idx:]

    # Signboard dataset splits (70/15/15)
    random.shuffle(signboard_annot)
    sb_total = len(signboard_annot)
    sb_train_idx = int(0.7 * sb_total)
    sb_val_idx = int(0.85 * sb_total)

    sb_train = signboard_annot[:sb_train_idx]
    sb_val = signboard_annot[sb_train_idx:sb_val_idx]
    sb_test = signboard_annot[sb_val_idx:]

    # Write splits
    splits = {
        "safety_train": safety_train,
        "safety_val": safety_val,
        "safety_test": safety_test,
        "signboard_train": sb_train,
        "signboard_val": sb_val,
        "signboard_test": sb_test,
    }

    for split_name, split_data in splits.items():
        output_file = os.path.join(splits_dir, f"{split_name}.jsonl")
        with open(output_file, 'w') as f:
            for item in split_data:
                f.write(json.dumps(item) + '\n')
        print(f"✓ {split_name}: {len(split_data)} images")

    print(f"\n✅ Created splits in {splits_dir}/")

def create_unified_dataset_summary():
    """Create summary statistics."""
    print("\n" + "="*80)
    print("STEP 4: Dataset Summary")
    print("="*80)

    summary = {
        "safety_dataset": {
            "total": 166,
            "critical": 21,
            "high": 27,
            "medium": 37,
            "safe": 81,
            "task": "Safety Classification (4-way)",
        },
        "signboard_dataset": {
            "total": 899,
            "task": "Image Captioning",
        },
        "combined": {
            "total_images": 1065,
            "tasks": ["Safety Classification", "Image Captioning"],
            "multi_task": True,
        },
    }

    output_file = "data/dataset_summary.json"
    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n📊 Dataset Summary:")
    print(f"   Safety Dataset: {summary['safety_dataset']['total']} images")
    print(f"     - Critical: {summary['safety_dataset']['critical']}")
    print(f"     - High: {summary['safety_dataset']['high']}")
    print(f"     - Medium: {summary['safety_dataset']['medium']}")
    print(f"     - Safe: {summary['safety_dataset']['safe']}")
    print(f"   Signboard Dataset: {summary['signboard_dataset']['total']} images")
    print(f"   Total Combined: {summary['combined']['total_images']} images")
    print(f"\n✅ Saved {output_file}")

def main():
    """Run all steps."""
    print("\n" + "█"*80)
    print("  UNIFIED DATASET CREATION")
    print("█"*80)

    # Create annotations
    safety_annot = create_safety_annotations()
    signboard_annot = create_signboard_annotations()

    # Create splits
    create_data_splits(safety_annot, signboard_annot)

    # Summary
    create_unified_dataset_summary()

    print("\n" + "="*80)
    print("✅ ALL DONE!")
    print("="*80)
    print("\nNext Steps:")
    print("1. python training/train_unified.py")
    print("2. python apps/edge_demo.py")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()

