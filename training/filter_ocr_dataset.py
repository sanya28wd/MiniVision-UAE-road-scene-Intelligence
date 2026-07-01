"""
Week 7 - Filter Dataset to OCR-Rich Images Only

This script filters the dataset to keep only images with meaningful OCR text (>10 characters).
This ensures a clean ablation study where OCR context is available for all images.

Usage:
    python training/filter_ocr_dataset.py
"""

import json
from pathlib import Path
from collections import defaultdict


def load_annotations(annotations_file):
    """Load caption annotations."""
    data = []
    with open(annotations_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def load_ocr_results(ocr_cache_file):
    """Load OCR results from cache."""
    ocr_map = {}
    try:
        with open(ocr_cache_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    ocr_map[item['image_id']] = item.get('ocr_text', '')
    except FileNotFoundError:
        print(f"⚠️  OCR cache not found: {ocr_cache_file}")
    return ocr_map


def filter_dataset(annotations, ocr_map, min_ocr_length=10):
    """
    Filter annotations to keep only images with meaningful OCR.

    Args:
        annotations: List of annotation dictionaries
        ocr_map: Dictionary mapping image_id to OCR text
        min_ocr_length: Minimum OCR text length to keep (default: 10)

    Returns:
        Tuple of (kept_annotations, removed_annotations, stats)
    """
    kept = []
    removed = []
    stats = {
        'total': len(annotations),
        'kept': 0,
        'removed': 0,
        'removed_images': []
    }

    for ann in annotations:
        image_id = ann.get('image_id', '')
        ocr_text = ocr_map.get(image_id, '')

        # Handle both string and list formats
        if isinstance(ocr_text, list):
            ocr_text = ' '.join(ocr_text)

        ocr_length = len(str(ocr_text).strip())

        if ocr_length >= min_ocr_length:
            kept.append(ann)
            stats['kept'] += 1
        else:
            removed.append(ann)
            stats['removed'] += 1
            stats['removed_images'].append({
                'image_id': image_id,
                'caption': ann.get('caption', '')[:50],
                'ocr_length': ocr_length,
                'ocr_text': ocr_text[:30] if ocr_text else '[empty]'
            })

    return kept, removed, stats


def save_filtered_annotations(kept_annotations, output_file):
    """Save filtered annotations to file."""
    with open(output_file, 'w', encoding='utf-8') as f:
        for ann in kept_annotations:
            f.write(json.dumps(ann, ensure_ascii=False) + '\n')
    print(f"✅ Saved {len(kept_annotations)} filtered annotations to: {output_file}")


def main():
    print("=" * 80)
    print("WEEK 7 - Filter Dataset to OCR-Rich Images")
    print("=" * 80 + "\n")

    # Paths
    annotations_file = "data/annotations/captions_blip_draft.jsonl"
    ocr_cache_file = "evaluation/week7_ocr_cache.jsonl"
    output_file = "data/annotations/captions_blip_ocr_filtered.jsonl"

    # Check if files exist
    if not Path(annotations_file).exists():
        print(f"❌ Error: {annotations_file} not found!")
        return

    if not Path(ocr_cache_file).exists():
        print(f"⚠️  Warning: {ocr_cache_file} not found. Skipping OCR filtering.")
        return

    # Load data
    print(f"📖 Loading annotations from: {annotations_file}")
    annotations = load_annotations(annotations_file)
    print(f"✅ Loaded {len(annotations)} annotations\n")

    print(f"📖 Loading OCR results from: {ocr_cache_file}")
    ocr_map = load_ocr_results(ocr_cache_file)
    print(f"✅ Loaded OCR for {len(ocr_map)} images\n")

    # Filter dataset
    print("🔍 Filtering dataset to keep only images with meaningful OCR (>10 chars)...\n")
    kept, removed, stats = filter_dataset(annotations, ocr_map, min_ocr_length=10)

    # Print stats
    print(f"📊 FILTERING RESULTS:")
    print(f"   Total annotations: {stats['total']}")
    print(f"   ✅ Kept (with OCR): {stats['kept']} ({100*stats['kept']/stats['total']:.1f}%)")
    print(f"   ❌ Removed (no OCR): {stats['removed']} ({100*stats['removed']/stats['total']:.1f}%)\n")

    if stats['removed'] > 0:
        print(f"📋 REMOVED IMAGES:")
        for img_info in stats['removed_images']:
            print(f"   - {img_info['image_id']}")
            print(f"     Caption: {img_info['caption']}")
            print(f"     OCR length: {img_info['ocr_length']} chars")
            print(f"     OCR text: {img_info['ocr_text']}")
        print()

    # Save filtered dataset
    print(f"💾 Saving filtered annotations to: {output_file}")
    save_filtered_annotations(kept, output_file)

    print("\n" + "=" * 80)
    print("✅ FILTERING COMPLETE!")
    print("=" * 80)
    print(f"\n📝 Next steps:")
    print(f"   1. Retrain with filtered dataset:")
    print(f"      python training/train_decoder_ocr.py \\")
    print(f"        --annotations {output_file} \\")
    print(f"        --epochs 5 \\")
    print(f"        --extract-ocr")
    print(f"\n   2. Compare results (cleaner ablation study)")
    print(f"   3. All {stats['kept']} images now have meaningful OCR context!")


if __name__ == '__main__':
    main()


