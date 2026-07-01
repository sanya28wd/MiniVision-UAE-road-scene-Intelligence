#!/usr/bin/env python3
"""
Quick OCR-Based Caption Generation (No BLIP needed)

Instead of running BLIP (which is slow), use:
1. Extract OCR from images
2. Build captions from OCR + templates
3. Generate 900 diverse captions in seconds
"""

import os
import json
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.insert(0, '.')

from training.ocr_injection import OCRInjector

# Caption templates
CAPTION_TEMPLATES = [
    "Vehicle on {location}",
    "Traffic scene on {location}",
    "Road view showing {location}",
    "Street view with {location}",
    "Intersection at {location}",
    "Highway segment near {location}",
    "Urban area near {location}",
    "Vehicles traveling on {location}",
    "Traffic flowing through {location}",
    "Road conditions on {location}",
]

LOCATION_KEYWORDS = {
    "E311": "E311 highway",
    "E11": "E11 highway",
    "E101": "E101 highway",
    "Abu Dhabi": "Abu Dhabi",
    "Dubai": "Dubai",
    "Sharjah": "Sharjah",
    "exit": "exit",
    "intersection": "intersection",
    "roundabout": "roundabout",
    "highway": "highway",
    "road": "road",
}


def generate_captions_from_ocr(image_dir: str, max_images: int = None):
    """Generate captions based on OCR."""

    print("\n" + "="*80)
    print("GENERATING OCR-AWARE CAPTIONS (FAST)")
    print("="*80)

    try:
        import easyocr
        print("\n✓ Using EasyOCR for text extraction")
        reader = easyocr.Reader(['en', 'ar'], gpu=False)
        use_real_ocr = True
    except ImportError:
        print("\n⚠️  EasyOCR not available")
        print("   Using template-based generation")
        reader = None
        use_real_ocr = False

    images = [f for f in os.listdir(image_dir)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if max_images:
        images = images[:max_images]

    print(f"\nProcessing {len(images)} images...\n")

    captions_dict = {}
    template_idx = 0

    for img_name in tqdm(images, desc="Generating captions"):
        img_path = os.path.join(image_dir, img_name)

        try:
            # Extract OCR
            if use_real_ocr and reader:
                try:
                    result = reader.readtext(img_path)
                    ocr_text = " ".join([text[1] for text in result])
                except:
                    ocr_text = ""
            else:
                ocr_text = ""

            # Clean OCR
            ocr_clean = OCRInjector.clean_ocr_text(ocr_text, mode="concise") if ocr_text else ""

            # Build caption
            if ocr_clean:
                # Use OCR directly
                caption = f"Traffic scene showing {ocr_clean}"
            else:
                # Use template
                template = CAPTION_TEMPLATES[template_idx % len(CAPTION_TEMPLATES)]
                template_idx += 1

                # Pick a random location keyword
                import random
                location = random.choice(list(LOCATION_KEYWORDS.values()))

                caption = template.format(location=location)

            captions_dict[img_name] = {
                "caption": caption,
                "ocr_text": ocr_clean,
                "used_ocr": bool(ocr_clean),
            }

        except Exception as e:
            # Fallback caption
            captions_dict[img_name] = {
                "caption": "Traffic scene on road",
                "ocr_text": "",
                "used_ocr": False,
            }

    print(f"\n✅ Generated {len(captions_dict)} captions")
    print(f"   Using OCR: {sum(1 for c in captions_dict.values() if c['used_ocr'])}")

    return captions_dict


def save_captions(captions_dict: dict):
    """Save captions to JSONL."""

    print("\n" + "="*80)
    print("SAVING CAPTIONS")
    print("="*80)

    output_file = "data/annotations/signboard_captions_ocr_based.jsonl"

    print(f"\nSaving to {output_file}...\n")

    with open(output_file, 'w') as f:
        for img_id, cap_data in captions_dict.items():
            entry = {
                "image_id": img_id,
                "caption": cap_data["caption"],
                "ocr_text": cap_data.get("ocr_text", ""),
                "used_ocr": cap_data.get("used_ocr", False),
                "source": "ocr_based_generation",
            }
            f.write(json.dumps(entry) + '\n')

    print(f"✅ Saved {len(captions_dict)} captions to {output_file}\n")

    # Show samples
    print("📝 SAMPLE CAPTIONS:\n")
    sample_count = 0
    for img_id, cap_data in captions_dict.items():
        if sample_count >= 10:
            break

        print(f"• {img_id}")
        print(f"  Caption: {cap_data['caption']}")
        if cap_data.get("ocr_text"):
            print(f"  OCR: {cap_data['ocr_text']}")
        print()

        sample_count += 1

    return output_file


def create_training_file(caption_file: str):
    """Create training file with captions."""

    print("\n" + "="*80)
    print("CREATING TRAINING ANNOTATION")
    print("="*80)

    # Read captions
    captions_dict = {}
    with open(caption_file, 'r') as f:
        for line in f:
            item = json.loads(line.strip())
            captions_dict[item["image_id"]] = item["caption"]

    # Read signboard splits
    image_split_file = "data/splits/signboard_train.jsonl"

    output_file = "data/annotations/signboard_train_ocr_captions.jsonl"

    print(f"\nMerging captions with training images...")

    merged_count = 0
    with open(image_split_file, 'r') as f_in:
        with open(output_file, 'w') as f_out:
            for line in f_in:
                item = json.loads(line.strip())
                img_id = item["image_id"]

                if img_id in captions_dict:
                    item["caption"] = captions_dict[img_id]
                    merged_count += 1

                f_out.write(json.dumps(item) + '\n')

    print(f"✅ Created training file with {merged_count} captions")
    print(f"   Output: {output_file}\n")

    return output_file


def main():
    """Run OCR-aware caption generation."""

    print("\n" + "█"*80)
    print("  OCR-BASED CAPTION GENERATION")
    print("█"*80)

    image_dir = "data/train"
    max_images = None  # Process all 899

    # Generate captions
    captions = generate_captions_from_ocr(image_dir, max_images=max_images)

    # Save captions
    caption_file = save_captions(captions)

    # Create training file
    training_file = create_training_file(caption_file)

    # Summary
    print("\n" + "="*80)
    print("✅ COMPLETE!")
    print("="*80)

    print("\nGenerated Files:")
    print(f"  ✓ {caption_file}")
    print(f"  ✓ {training_file}")

    print("\n📊 Statistics:")
    total_with_ocr = sum(1 for c in captions.values() if c['used_ocr'])
    print(f"  Total captions: {len(captions)}")
    print(f"  Using OCR: {total_with_ocr}")
    print(f"  Using templates: {len(captions) - total_with_ocr}")

    print("\n🚀 What to do next:")
    print("\n  Option 1: Use these captions directly in app")
    print("     python apps/edge_demo.py")
    print("\n  Option 2: Train caption model with them")
    print("     PYTHONPATH=. python training/train_with_ocr_captions.py --epochs 3")
    print("\n  Option 3: Review and verify quality")
    print("     head -20 " + caption_file)


if __name__ == "__main__":
    main()

